# main.py - Enhanced Voice AI Gmail Assistant
import asyncio
import json
import os
import logging
from datetime import datetime, timedelta
from typing import List, Dict, Any, Optional
import threading
from dataclasses import dataclass, asdict
import re
import difflib

import speech_recognition as sr
import pyttsx3
from google.auth.transport.requests import Request
from google.oauth2.credentials import Credentials
from google_auth_oauthlib.flow import InstalledAppFlow
from googleapiclient.discovery import build
from openai import OpenAI
import streamlit as st
import pandas as pd
from concurrent.futures import ThreadPoolExecutor
import base64
import email
from email.mime.text import MIMEText
from email.mime.multipart import MIMEMultipart

# Configure logging
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(levelname)s - %(message)s',
    handlers=[
        logging.FileHandler('voice_assistant.log'),
        logging.StreamHandler()
    ]
)
logger = logging.getLogger(__name__)

@dataclass
class EmailMessage:
    id: str
    thread_id: str
    subject: str
    sender: str
    sender_email: str
    recipient: str
    date: str
    body: str
    snippet: str
    labels: List[str]
    is_unread: bool

@dataclass
class EmailThread:
    thread_id: str
    subject: str
    participants: List[str]
    participant_emails: List[str]
    message_count: int
    latest_date: str
    earliest_date: str
    messages: List[EmailMessage]
    importance_score: float
    action_items: List[str]
    summary: str
    primary_sender: str

@dataclass
class CommandResult:
    success: bool
    message: str
    data: Any = None

class VoiceCommandParser:
    """Enhanced parser for voice commands"""
    
    def __init__(self):
        self.time_patterns = {
            'last_24_hours': ['last 24 hours', '24 hours', 'today', 'past day', 'yesterday'],
            'last_week': ['last week', 'past week', 'this week', '7 days'],
            'last_month': ['last month', 'past month', 'this month', '30 days'],
            'last_3_days': ['last 3 days', 'past 3 days', '3 days'],
            'last_2_weeks': ['last 2 weeks', 'past 2 weeks', '14 days', 'two weeks']
        }
        
        self.command_patterns = {
            'summarize_from_person': [
                'summarize email thread from',
                'summarize emails from',
                'what did {} say',
                'emails from {}',
                'messages from {}'
            ],
            'summarize_timeframe': [
                'summarize emails in',
                'summarize emails from',
                'show me emails from',
                'what emails came in'
            ],
            'summarize_all': [
                'summarize all emails',
                'summarize my emails',
                'email summary',
                'inbox summary'
            ],
            'important_emails': [
                'important emails',
                'urgent emails',
                'priority emails'
            ]
        }
    
    def parse_command(self, command: str) -> Dict[str, Any]:
        """Parse voice command and extract intent and parameters"""
        command_lower = command.lower().strip()
        
        result = {
            'intent': 'unknown',
            'person': None,
            'timeframe': None,
            'raw_command': command,
            'confidence': 0.0
        }
        
        # Check for person-specific email summarization
        person_match = self._extract_person_from_command(command_lower)
        if person_match:
            result['intent'] = 'summarize_from_person'
            result['person'] = person_match
            result['confidence'] = 0.9
            return result
        
        # Check for timeframe-specific summarization
        timeframe_match = self._extract_timeframe_from_command(command_lower)
        if timeframe_match and any(keyword in command_lower for keyword in ['summarize', 'emails', 'show']):
            result['intent'] = 'summarize_timeframe'
            result['timeframe'] = timeframe_match
            result['confidence'] = 0.8
            return result
        
        # Check for general email summarization
        if any(pattern in command_lower for pattern in ['summarize all', 'summarize my', 'email summary', 'inbox summary']):
            result['intent'] = 'summarize_all'
            result['timeframe'] = 'last_week'  # Default
            result['confidence'] = 0.7
            return result
        
        # Check for important emails
        if any(keyword in command_lower for keyword in ['important', 'urgent', 'priority']):
            result['intent'] = 'important_emails'
            result['confidence'] = 0.6
            return result
        
        return result
    
    def _extract_person_from_command(self, command: str) -> Optional[str]:
        """Extract person name from command"""
        # Patterns to look for person names
        patterns = [
            r'from\s+([a-zA-Z]+(?:\s+[a-zA-Z]+)?)',
            r'by\s+([a-zA-Z]+(?:\s+[a-zA-Z]+)?)',
            r'what did\s+([a-zA-Z]+(?:\s+[a-zA-Z]+)?)\s+say',
            r'emails from\s+([a-zA-Z]+(?:\s+[a-zA-Z]+)?)',
            r'messages from\s+([a-zA-Z]+(?:\s+[a-zA-Z]+)?)'
        ]
        
        for pattern in patterns:
            match = re.search(pattern, command)
            if match:
                person_name = match.group(1).strip().title()
                # Filter out common false positives
                if person_name.lower() not in ['the', 'last', 'past', 'this', 'today', 'yesterday']:
                    return person_name
        
        return None
    
    def _extract_timeframe_from_command(self, command: str) -> Optional[str]:
        """Extract timeframe from command"""
        for timeframe, patterns in self.time_patterns.items():
            for pattern in patterns:
                if pattern in command:
                    return timeframe
        
        # Check for specific number patterns
        number_patterns = [
            (r'last (\d+) hours?', 'hours'),
            (r'last (\d+) days?', 'days'),
            (r'past (\d+) hours?', 'hours'),
            (r'past (\d+) days?', 'days')
        ]
        
        for pattern, unit in number_patterns:
            match = re.search(pattern, command)
            if match:
                number = int(match.group(1))
                return f'last_{number}_{unit}'
        
        return None

class GmailManager:
    """Enhanced Gmail API operations with better filtering"""
    
    SCOPES = [
        'https://www.googleapis.com/auth/gmail.readonly'
    ]
    
    def __init__(self, credentials_file='credentials.json', token_file='token.json'):
        self.credentials_file = credentials_file
        self.token_file = token_file
        self.service = None
        self.creds = None
        
    def authenticate(self):
        """Authenticate with Gmail API"""
        try:
            if os.path.exists(self.token_file):
                self.creds = Credentials.from_authorized_user_file(self.token_file, self.SCOPES)
            
            if not self.creds or not self.creds.valid:
                if self.creds and self.creds.expired and self.creds.refresh_token:
                    self.creds.refresh(Request())
                else:
                    flow = InstalledAppFlow.from_client_secrets_file(
                        self.credentials_file, self.SCOPES)
                    self.creds = flow.run_local_server(port=0)
                
                with open(self.token_file, 'w') as token:
                    token.write(self.creds.to_json())
            
            self.service = build('gmail', 'v1', credentials=self.creds)
            logger.info("Successfully authenticated with Gmail API")
            return True
            
        except Exception as e:
            logger.error(f"Gmail authentication failed: {e}")
            return False
    
    def get_messages_by_timeframe(self, timeframe: str, max_results=100) -> List[Dict]:
        """Get messages based on timeframe"""
        try:
            query = self._build_timeframe_query(timeframe)
            logger.info(f"Gmail query: {query}")
            
            result = self.service.users().messages().list(
                userId='me',
                q=query,
                maxResults=max_results
            ).execute()
            
            messages = result.get('messages', [])
            logger.info(f"Found {len(messages)} messages for timeframe: {timeframe}")
            return messages
            
        except Exception as e:
            logger.error(f"Error fetching messages by timeframe: {e}")
            return []
    
    def get_messages_from_person(self, person_name: str, timeframe: str = 'last_week', max_results=50) -> List[Dict]:
        """Get messages from a specific person"""
        try:
            # Build query with person and timeframe
            time_query = self._build_timeframe_query(timeframe)
            person_query = f'from:({person_name})'
            
            # Try exact name match first
            query = f'{person_query} {time_query}'
            
            result = self.service.users().messages().list(
                userId='me',
                q=query,
                maxResults=max_results
            ).execute()
            
            messages = result.get('messages', [])
            
            # If no exact match, try partial name matching
            if not messages:
                # Split name and try each part
                name_parts = person_name.lower().split()
                for part in name_parts:
                    if len(part) > 2:  # Only try meaningful parts
                        query = f'from:{part} {time_query}'
                        result = self.service.users().messages().list(
                            userId='me',
                            q=query,
                            maxResults=max_results
                        ).execute()
                        
                        messages = result.get('messages', [])
                        if messages:
                            break
            
            logger.info(f"Found {len(messages)} messages from {person_name}")
            return messages
            
        except Exception as e:
            logger.error(f"Error fetching messages from person: {e}")
            return []
    
    def _build_timeframe_query(self, timeframe: str) -> str:
        """Build Gmail query for timeframe"""
        now = datetime.now()
        
        if timeframe == 'last_24_hours':
            date = (now - timedelta(days=1)).strftime('%Y/%m/%d')
            return f'after:{date}'
        elif timeframe == 'last_week':
            date = (now - timedelta(days=7)).strftime('%Y/%m/%d')
            return f'after:{date}'
        elif timeframe == 'last_month':
            date = (now - timedelta(days=30)).strftime('%Y/%m/%d')
            return f'after:{date}'
        elif timeframe == 'last_3_days':
            date = (now - timedelta(days=3)).strftime('%Y/%m/%d')
            return f'after:{date}'
        elif timeframe == 'last_2_weeks':
            date = (now - timedelta(days=14)).strftime('%Y/%m/%d')
            return f'after:{date}'
        elif timeframe.startswith('last_') and timeframe.endswith('_hours'):
            hours = int(timeframe.split('_')[1])
            timestamp = int((now - timedelta(hours=hours)).timestamp())
            return f'after:{timestamp}'
        elif timeframe.startswith('last_') and timeframe.endswith('_days'):
            days = int(timeframe.split('_')[1])
            date = (now - timedelta(days=days)).strftime('%Y/%m/%d')
            return f'after:{date}'
        else:
            # Default to last week
            date = (now - timedelta(days=7)).strftime('%Y/%m/%d')
            return f'after:{date}'
    
    def get_message_details(self, message_id: str) -> Optional[EmailMessage]:
        """Get detailed information for a specific message with comprehensive debugging"""
        
    # Input validation
        if not message_id:
            logger.error("get_message_details: message_id is empty or None")
            return None
    
        if not isinstance(message_id, str):
            logger.error(f"get_message_details: message_id must be string, got {type(message_id)}: {message_id}")
            return None
    
        logger.info(f"get_message_details: Fetching details for message_id: {message_id}")
    
        try:
        # Check if service is initialized
            if not hasattr(self, 'service') or self.service is None:
                logger.error("get_message_details: Gmail service not initialized")
                return None
        
            logger.debug(f"get_message_details: Making Gmail API call for message {message_id}")
        
        # Make the API call with detailed logging
            message = self.service.users().messages().get(
            userId='me',
            id=message_id,
            
            format='full'
            ).execute()
        
            logger.debug(f"get_message_details: Successfully retrieved message. Keys: {list(message.keys())}")
        
        # Validate message structure
            if 'payload' not in message:
                logger.error(f"get_message_details: Message {message_id} missing 'payload' field. Available keys: {list(message.keys())}")
                return None
        
            payload = message['payload']
            logger.debug(f"get_message_details: Payload keys: {list(payload.keys())}")
        
            headers = payload.get('headers', [])
            logger.debug(f"get_message_details: Found {len(headers)} headers")
        
            if not headers:
                logger.warning(f"get_message_details: No headers found for message {message_id}")
        
        # Extract headers with detailed logging
            logger.debug("get_message_details: Extracting headers...")
        
        # Log all available headers for debugging
            available_headers = [h.get('name', 'UNKNOWN') for h in headers]
            logger.debug(f"get_message_details: Available headers: {available_headers}")
        
            try:
                subject = next((h['value'] for h in headers if h['name'] == 'Subject'), 'No Subject')
                logger.debug(f"get_message_details: Subject: {subject[:50]}..." if len(subject) > 50 else f"get_message_details: Subject: {subject}")
            except Exception as e:
                logger.error(f"get_message_details: Error extracting subject: {e}")
                subject = 'No Subject'
        
            try:
                sender_full = next((h['value'] for h in headers if h['name'] == 'From'), 'Unknown Sender')
                logger.debug(f"get_message_details: Sender (full): {sender_full}")
            except Exception as e:
                logger.error(f"get_message_details: Error extracting sender: {e}")
                sender_full = 'Unknown Sender'
        
            try:
                recipient = next((h['value'] for h in headers if h['name'] == 'To'), 'Unknown Recipient')
                logger.debug(f"get_message_details: Recipient: {recipient}")
            except Exception as e:
                logger.error(f"get_message_details: Error extracting recipient: {e}")
                recipient = 'Unknown Recipient'
        
            try:
                date = next((h['value'] for h in headers if h['name'] == 'Date'), '')
                logger.debug(f"get_message_details: Date: {date}")
            except Exception as e:
                logger.error(f"get_message_details: Error extracting date: {e}")
                date = ''
        
        # Extract sender details with error handling
            logger.debug("get_message_details: Extracting sender details...")
        
            try:
                if hasattr(self, '_extract_email_from_address'):
                    sender_email = self._extract_email_from_address(sender_full)
                    logger.debug(f"get_message_details: Extracted sender email: {sender_email}")
                else:
                    logger.error("get_message_details: _extract_email_from_address method not found")
                    sender_email = sender_full
            except Exception as e:
                logger.error(f"get_message_details: Error extracting sender email: {e}")
                sender_email = sender_full
        
            try:
                if hasattr(self, '_extract_name_from_address'):
                    sender_name = self._extract_name_from_address(sender_full)
                    logger.debug(f"get_message_details: Extracted sender name: {sender_name}")
                else:
                    logger.error("get_message_details: _extract_name_from_address method not found")
                    sender_name = sender_full
            except Exception as e:
                logger.error(f"get_message_details: Error extracting sender name: {e}")
                sender_name = sender_full
        
        # Extract body with error handling
            logger.debug("get_message_details: Extracting message body...")
        
            try:
                if hasattr(self, '_extract_message_body'):
                    body = self._extract_message_body(payload)
                    body_preview = body[:100] + "..." if len(body) > 100 else body
                    logger.debug(f"get_message_details: Extracted body (preview): {body_preview}")
                else:
                    logger.error("get_message_details: _extract_message_body method not found")
                    body = "Body extraction method not available"
            except Exception as e:
                logger.error(f"get_message_details: Error extracting body: {e}")
                body = f"Error extracting body: {str(e)}"
        
        # Extract metadata
            try:
                thread_id = message.get('threadId', '')
                logger.debug(f"get_message_details: Thread ID: {thread_id}")
            except Exception as e:
                logger.error(f"get_message_details: Error extracting thread_id: {e}")
                thread_id = ''
        
            try:
                snippet = message.get('snippet', '')
                logger.debug(f"get_message_details: Snippet: {snippet[:50]}..." if len(snippet) > 50 else f"get_message_details: Snippet: {snippet}")
            except Exception as e:
                logger.error(f"get_message_details: Error extracting snippet: {e}")
                snippet = ''
        
            try:
                labels = message.get('labelIds', [])
                logger.debug(f"get_message_details: Labels: {labels}")
            except Exception as e:
                logger.error(f"get_message_details: Error extracting labels: {e}")
                labels = []
        
            try:
                is_unread = 'UNREAD' in labels
                logger.debug(f"get_message_details: Is unread: {is_unread}")
            except Exception as e:
                logger.error(f"get_message_details: Error checking unread status: {e}")
                is_unread = False
        
        # Validate EmailMessage class exists
            try:
                email_message = EmailMessage(
                id=message_id,
                thread_id=thread_id,
                subject=subject,
                sender=sender_name,
                sender_email=sender_email,
                recipient=recipient,
                date=date,
                body=body,
                snippet=snippet,
                labels=labels,
                is_unread=is_unread
            )
            
                logger.info(f"get_message_details: Successfully created EmailMessage object for {message_id}")
                return email_message
            
            except NameError as e:
                logger.error(f"get_message_details: EmailMessage class not found: {e}")
                return None
            except Exception as e:
                logger.error(f"get_message_details: Error creating EmailMessage object: {e}")
                return None
            
        except Exception as e:
        # Detailed error logging
            error_type = type(e).__name__
            error_msg = str(e)
        
            logger.error(f"get_message_details: {error_type} occurred for message {message_id}")
            logger.error(f"get_message_details: Error details: {error_msg}")
        
        # Log additional context based on error type
            if "HttpError" in error_type:
                logger.error("get_message_details: This appears to be a Gmail API error")
                if "403" in error_msg:
                    logger.error("get_message_details: 403 Forbidden - Check API permissions and quotas")
                elif "404" in error_msg:
                    logger.error("get_message_details: 404 Not Found - Message may have been deleted")
                elif "429" in error_msg:
                    logger.error("get_message_details: 429 Rate Limited - Too many requests")
            elif "AttributeError" in error_type:
                logger.error("get_message_details: Missing attribute - Check object initialization")
            elif "KeyError" in error_type:
                logger.error("get_message_details: Missing key in response - API response structure may have changed")
        
        # Log the full exception traceback in debug mode
            logger.exception(f"get_message_details: Full traceback for message {message_id}:")
        
        return None

    
    def _extract_email_from_address(self, address: str) -> str:
        """Extract email address from full address string"""
        import re
        email_pattern = r'<(.+?)>|([a-zA-Z0-9._%+-]+@[a-zA-Z0-9.-]+\.[a-zA-Z]{2,})'
        match = re.search(email_pattern, address)
        if match:
            return match.group(1) or match.group(2)
        return address
    
    def _extract_name_from_address(self, address: str) -> str:
        """Extract name from full address string"""
        if '<' in address:
            name = address.split('<')[0].strip().strip('"')
            return name if name else self._extract_email_from_address(address)
        return address
    
    def _extract_message_body(self, payload):
        """Extract message body from payload"""
        body = ""
        
        if 'parts' in payload:
            for part in payload['parts']:
                if part['mimeType'] == 'text/plain' and 'data' in part['body']:
                    body = base64.urlsafe_b64decode(part['body']['data']).decode('utf-8')
                    break
                elif part['mimeType'] == 'text/html' and 'data' in part['body'] and not body:
                    body = base64.urlsafe_b64decode(part['body']['data']).decode('utf-8')
        elif 'body' in payload and 'data' in payload['body']:
            body = base64.urlsafe_b64decode(payload['body']['data']).decode('utf-8')
        
        return body[:1000]  # Limit body length
    
    def get_threads_from_messages(self, messages: List[Dict]) -> List[EmailThread]:
        """Convert messages to email threads with analysis"""
        threads_dict = {}
        
        with ThreadPoolExecutor(max_workers=2) as executor:
            future_to_id = {
                executor.submit(self.get_message_details, msg['id']): msg['id'] 
                for msg in messages
            }
            
            for future in future_to_id:
                message = future.result()
                if message:
                    thread_id = message.thread_id
                    if thread_id not in threads_dict:
                        threads_dict[thread_id] = []
                    threads_dict[thread_id].append(message)
        
        # Create EmailThread objects
        threads = []
        for thread_id, messages in threads_dict.items():
            if messages:
                messages.sort(key=lambda x: x.date)
                
                participants = list(set([msg.sender for msg in messages]))
                participant_emails = list(set([msg.sender_email for msg in messages]))
                
                # Find primary sender (most frequent)
                sender_counts = {}
                for msg in messages:
                    sender_counts[msg.sender] = sender_counts.get(msg.sender, 0) + 1
                primary_sender = max(sender_counts, key=sender_counts.get)
                
                thread = EmailThread(
                    thread_id=thread_id,
                    subject=messages[0].subject,
                    participants=participants,
                    participant_emails=participant_emails,
                    message_count=len(messages),
                    latest_date=messages[-1].date,
                    earliest_date=messages[0].date,
                    messages=messages,
                    importance_score=self._calculate_importance_score(messages),
                    action_items=[],
                    summary="",
                    primary_sender=primary_sender
                )
                
                threads.append(thread)
        
        # Sort by importance score
        threads.sort(key=lambda x: x.importance_score, reverse=True)
        return threads
    
    def _calculate_importance_score(self, messages: List[EmailMessage]) -> float:
        """Calculate importance score for a thread"""
        score = 0.0
        
        for message in messages:
            if message.is_unread:
                score += 2.0
            if 'IMPORTANT' in message.labels:
                score += 3.0
            if any(keyword in message.subject.lower() for keyword in ['urgent', 'important', 'asap', 'deadline']):
                score += 2.5
            if any(keyword in message.body.lower() for keyword in ['action required', 'please respond', 'need your']):
                score += 1.5
        
        return score / len(messages) if messages else 0.0

class AIAnalyzer:
    """Enhanced AI analyzer for email summarization"""
    
    def __init__(self, openai_api_key: str):
        self.openai = OpenAI(api_key=openai_api_key)
    
    def analyze_thread(self, thread: EmailThread) -> EmailThread:
        """Analyze a single email thread"""
        try:
            thread_content = self._prepare_thread_content(thread)
            analysis = self._generate_thread_analysis(thread_content, thread.subject)
            
            thread.summary = analysis.get('summary', 'No summary available')
            thread.action_items = analysis.get('action_items', [])
            
            return thread
            
        except Exception as e:
            logger.error(f"Error analyzing thread {thread.thread_id}: {e}")
            thread.summary = f"Thread with {thread.message_count} messages from {thread.primary_sender}"
            return thread
    
    def _prepare_thread_content(self, thread: EmailThread) -> str:
        """Prepare thread content for AI analysis"""
        content = f"Email Thread: {thread.subject}\n"
        content += f"Primary Sender: {thread.primary_sender}\n"
        content += f"Participants: {', '.join(thread.participants)}\n"
        content += f"Message Count: {thread.message_count}\n"
        content += f"Date Range: {thread.earliest_date} to {thread.latest_date}\n\n"
        
        # Include up to last 3 messages for context
        for i, message in enumerate(thread.messages[-3:], 1):
            content += f"Message {i}:\n"
            content += f"From: {message.sender}\n"
            content += f"Date: {message.date}\n"
            content += f"Content: {message.body[:400]}...\n\n"
        
        return content
    
    def _generate_thread_analysis(self, content: str, subject: str) -> Dict:
        """Generate AI analysis of thread"""
        try:
            prompt = f"""
            Analyze this email thread and provide a voice-friendly summary suitable for audio playback:
            1. A concise 2-3 sentence summary that can be easily understood when spoken
            2. List of specific action items (if any)
            3. Key points or decisions made
            
            Make the summary conversational and clear for voice output.
            
            Email Thread Content:
            {content}
            
            Respond in JSON format:
            {{
                "summary": "Clear, voice-friendly summary here",
                "action_items": ["specific action 1", "specific action 2"],
                "key_points": ["key point 1", "key point 2"]
            }}
            """
            
            response = self.openai.chat.completions.create(
                model="gpt-5",
                messages=[
                    {"role": "system", "content": "You are an expert email analyst. Create clear, conversational summaries perfect for voice playback."},
                    {"role": "user", "content": prompt}
                ],
                temperature=0.3,
                max_tokens=400
            )
            
            result = response.choices[0].message.content
            return json.loads(result)
            
        except Exception as e:
            logger.error(f"AI analysis error: {e}")
            return {
                "summary": f"Email thread about {subject} with multiple messages",
                "action_items": [],
                "key_points": []
            }
    
    def generate_person_summary(self, threads: List[EmailThread], person_name: str) -> str:
        """Generate summary for emails from a specific person"""
        if not threads:
            return f"No recent emails found from {person_name}."
        
        total_messages = sum(thread.message_count for thread in threads)
        thread_count = len(threads)
        
        # Get key thread summaries
        key_summaries = []
        for thread in threads[:3]:  # Top 3 threads
            key_summaries.append(f"Thread about {thread.subject}: {thread.summary}")
        
        try:
            prompt = f"""
            Create a voice-friendly summary of emails from {person_name}:
            
            Total threads: {thread_count}
            Total messages: {total_messages}
            
            Key threads:
            {chr(10).join(key_summaries)}
            
            Create a 3-4 sentence summary suitable for voice playback that covers:
            1. Overall communication volume
            2. Main topics discussed
            3. Any important action items or updates
            
            Keep it conversational and clear for voice output.
            """
            
            response = self.openai.chat.completions.create(
                model="gpt-4",
                messages=[
                    {"role": "system", "content": "Create clear, voice-friendly email summaries."},
                    {"role": "user", "content": prompt}
                ],
                temperature=0.4,
                max_tokens=250
            )
            
            return response.choices[0].message.content.strip()
            
        except Exception as e:
            logger.error(f"Person summary generation error: {e}")
            return f"{person_name} sent you {total_messages} messages across {thread_count} threads. The main topics include {threads[0].subject if threads else 'various subjects'}."
    
    def generate_timeframe_summary(self, threads: List[EmailThread], timeframe: str) -> str:
        """Generate summary for emails in a specific timeframe"""
        if not threads:
            timeframe_readable = self._make_timeframe_readable(timeframe)
            return f"No emails found in the {timeframe_readable}."
        
        total_messages = sum(thread.message_count for thread in threads)
        unread_count = sum(1 for thread in threads if any(msg.is_unread for msg in thread.messages))
        
        # Get top senders
        sender_counts = {}
        for thread in threads:
            sender_counts[thread.primary_sender] = sender_counts.get(thread.primary_sender, 0) + 1
        
        top_senders = sorted(sender_counts.items(), key=lambda x: x[1], reverse=True)[:3]
        
        timeframe_readable = self._make_timeframe_readable(timeframe)
        
        try:
            # Prepare key threads for summary
            important_threads = [thread for thread in threads[:5] if thread.importance_score > 0.5]
            
            summary_parts = []
            summary_parts.append(f"In the {timeframe_readable}, you received {total_messages} messages across {len(threads)} email threads.")
            
            if unread_count > 0:
                summary_parts.append(f"{unread_count} threads have unread messages.")
            
            if top_senders:
                sender_names = [sender[0] for sender in top_senders[:2]]
                summary_parts.append(f"Most emails came from {', '.join(sender_names)}.")
            
            if important_threads:
                summary_parts.append(f"Key topics include: {important_threads[0].subject}")
                if len(important_threads) > 1:
                    summary_parts.append(f"and {important_threads[1].subject}.")
            
            return " ".join(summary_parts)
            
        except Exception as e:
            logger.error(f"Timeframe summary generation error: {e}")
            return f"In the {timeframe_readable}, you received {total_messages} messages across {len(threads)} email threads."
    
    def _make_timeframe_readable(self, timeframe: str) -> str:
        """Convert timeframe to readable format"""
        timeframe_map = {
            'last_24_hours': 'last 24 hours',
            'last_week': 'past week',
            'last_month': 'past month',
            'last_3_days': 'last 3 days',
            'last_2_weeks': 'past 2 weeks'
        }
        
        if timeframe in timeframe_map:
            return timeframe_map[timeframe]
        elif timeframe.startswith('last_') and '_hours' in timeframe:
            hours = timeframe.split('_')[1]
            return f"last {hours} hours"
        elif timeframe.startswith('last_') and '_days' in timeframe:
            days = timeframe.split('_')[1]
            return f"last {days} days"
        else:
            return timeframe.replace('_', ' ')

class EnhancedVoiceInterface:
    """Enhanced voice interface with better recognition and TTS"""
    
    def __init__(self):
        self.recognizer = sr.Recognizer()
        self.microphone = sr.Microphone()
        self.tts_engine = pyttsx3.init()
        
        # Configure TTS for better voice output
        voices = self.tts_engine.getProperty('voices')
        if voices:
            # Try to find a female voice first, then any available voice
            for voice in voices:
                if 'female' in voice.name.lower() or 'zira' in voice.name.lower():
                    self.tts_engine.setProperty('voice', voice.id)
                    break
        
        self.tts_engine.setProperty('rate', 160)  # Slightly faster for efficiency
        self.tts_engine.setProperty('volume', 0.9)
        
        # Adjust for ambient noise
        print("🎤 Adjusting for ambient noise... Please wait.")
        with self.microphone as source:
            self.recognizer.adjust_for_ambient_noise(source, duration=2)
        print("✅ Microphone calibrated.")
    
    def listen_for_command(self, timeout=15, phrase_time_limit=10) -> Optional[str]:
        """Listen for voice command with enhanced recognition"""
        try:
            print("🎤 Listening for command... (Say something like 'Summarize emails from John')")
            
            with self.microphone as source:
                # Listen with longer timeout for complex commands
                audio = self.recognizer.listen(
                    source, 
                    timeout=timeout, 
                    phrase_time_limit=phrase_time_limit
                )
            
            print("🔄 Processing speech...")
            
            # Try Google Speech Recognition first
            try:
                command = self.recognizer.recognize_google(audio, language='en-US')
                print(f"💬 You said: '{command}'")
                return command.lower()
            except sr.UnknownValueError:
                print("❓ Could not understand audio clearly. Please try again.")
                return None
            except sr.RequestError:
                # Fallback to offline recognition if available
                try:
                    command = self.recognizer.recognize_sphinx(audio)
                    print(f"💬 You said (offline): '{command}'")
                    return command.lower()
                except:
                    print("❌ Speech recognition service unavailable")
                    return None
                    
        except sr.WaitTimeoutError:
            print("⏰ Listening timeout. Please try again.")
            return None
        except Exception as e:
            logger.error(f"Voice recognition error: {e}")
            return None
    
    def speak(self, text: str, interrupt_on_input=True):
        """Enhanced text-to-speech with interruption capability"""
        try:
            # Clean text for better TTS
            clean_text = self._clean_text_for_speech(text)
            print(f"🔊 Speaking: {clean_text}")
            
            # Speak with ability to be interrupted
            self.tts_engine.say(clean_text)
            
            # if interrupt_on_input:
            #     # Run TTS in separate thread so it can be interrupted
            #     speech_thread = threading.Thread(target=self.tts_engine.runAndWait)
            #     speech_thread.daemon = True
            #     speech_thread.start()
            #     speech_thread.join()
            # else:
            #     self.tts_engine.runAndWait()
                
        except Exception as e:
            logger.error(f"TTS error: {e}")
            print(f"TTS Error. Text was: {text}")
    
    def _clean_text_for_speech(self, text: str) -> str:
        """Clean text to make it more suitable for speech synthesis"""
        # Remove email addresses for cleaner speech
        import re
        text = re.sub(r'[a-zA-Z0-9._%+-]+@[a-zA-Z0-9.-]+\.[a-zA-Z]{2,}', 'email address', text)
        
        # Replace common abbreviations
        replacements = {
            'e.g.,': 'for example,',
            'i.e.,': 'that is,',
            'etc.': 'and so on',
            'w/': 'with',
            'w/o': 'without',
            'FYI': 'for your information',
            'ASAP': 'as soon as possible',
            'Q&A': 'questions and answers'
        }
        
        for abbrev, replacement in replacements.items():
            text = text.replace(abbrev, replacement)
        
        # Remove excessive punctuation
        text = re.sub(r'[!]{2,}', '!', text)
        text = re.sub(r'[?]{2,}', '?', text)
        text = re.sub(r'\.{2,}', '.', text)
        
        return text
    
    def confirm_action(self, question: str) -> bool:
        """Ask for voice confirmation"""
        self.speak(f"{question} Say yes or no.")
        
        response = self.listen_for_command(timeout=10, phrase_time_limit=3)
        if response:
            return any(word in response for word in ['yes', 'yeah', 'yep', 'sure', 'okay', 'ok'])
        return False

class VoiceGmailAssistant:
    """Enhanced Voice Gmail Assistant with specific command processing"""
    
    def __init__(self):
        # Load environment variables
        self.openai_api_key = OpenAI(api_key="")

        if not self.openai_api_key:
            raise ValueError("OPENAI_API_KEY environment variable not set")
        
        # Initialize components
        self.gmail_manager = GmailManager()
        self.ai_analyzer = AIAnalyzer(self.openai_api_key)
        self.voice_interface = EnhancedVoiceInterface()
        self.command_parser = VoiceCommandParser()
        
        # State
        self.is_running = False
        self.last_threads = []
        self.is_authenticated = False
    
    def initialize(self):
        """Initialize the assistant"""
        print("🚀 Initializing Voice Gmail Assistant...")
        
        # Authenticate with Gmail
        if not self.gmail_manager.authenticate():
            raise Exception("Failed to authenticate with Gmail")
        
        self.is_authenticated = True
        
        welcome_message = """
        Voice Gmail Assistant is ready! Here are some commands you can try:
        - Summarize email thread from John
        - Summarize emails from Christine  
        - Summarize emails in last 24 hours
        - Show me important emails
        - What are my action items
        - Help me with email commands
        """
        
        self.voice_interface.speak("Voice Gmail Assistant initialized and ready!")
        print("✅ Assistant ready!")
        print(welcome_message)
    
    def run(self):
        """Enhanced main run loop"""
        self.is_running = True
        
        self.voice_interface.speak("I'm listening for your email commands. You can ask me to summarize emails from specific people or time periods.")
        
        while self.is_running:
            try:
                # Listen for command with longer timeout for complex queries
                command = self.voice_interface.listen_for_command(timeout=20, phrase_time_limit=15)
                
                if command:
                    # Parse and process command
                    parsed_command = self.command_parser.parse_command(command)
                    
                    if parsed_command['confidence'] > 0.5:
                        self.process_parsed_command(parsed_command)
                    else:
                        self.handle_unclear_command(command)
                else:
                    # If no command heard, give a gentle prompt
                    print("💤 Still listening... Try saying a command like 'Summarize emails from John'")
                
            except KeyboardInterrupt:
                print("\n👋 Shutting down...")
                self.voice_interface.speak("Goodbye!")
                self.is_running = False
            except Exception as e:
                logger.error(f"Error in main loop: {e}")
                self.voice_interface.speak("I encountered an error. Let me try again.")
    
    def process_parsed_command(self, parsed_command: Dict[str, Any]):
        """Process parsed voice command"""
        intent = parsed_command['intent']
        
        print(f"📝 Processing intent: {intent}")
        print(f"📊 Confidence: {parsed_command['confidence']:.2f}")
        
        if intent == 'summarize_from_person':
            self.handle_person_email_summary(parsed_command['person'])
            
        elif intent == 'summarize_timeframe':
            self.handle_timeframe_email_summary(parsed_command['timeframe'])
            
        elif intent == 'summarize_all':
            self.handle_general_email_summary(parsed_command.get('timeframe', 'last_week'))
            
        elif intent == 'important_emails':
            self.handle_important_emails()
            
        else:
            self.handle_unclear_command(parsed_command['raw_command'])
    
    def handle_person_email_summary(self, person_name: str):
        """Handle email summary request for specific person"""
        try:
            self.voice_interface.speak(f"Looking for emails from {person_name}. Please wait a moment.")
            print(f"🔍 Searching for emails from: {person_name}")
            
            # Get messages from the person
            messages = self.gmail_manager.get_messages_from_person(person_name, 'last_week')
            
            if not messages:
                self.voice_interface.speak(f"I couldn't find any recent emails from {person_name}. They might not have emailed you recently, or the name might not match exactly.")
                return
            
            # Convert to threads
            threads = self.gmail_manager.get_threads_from_messages(messages)
            
            if not threads:
                self.voice_interface.speak(f"No email threads found from {person_name}.")
                return
            
            print(f"📧 Found {len(threads)} email threads from {person_name}")
            
            # Analyze threads with AI
            self.voice_interface.speak("Analyzing the email threads. This will take a moment.")
            
            analyzed_threads = []
            for thread in threads[:5]:  # Analyze top 5 threads
                analyzed_thread = self.ai_analyzer.analyze_thread(thread)
                analyzed_threads.append(analyzed_thread)
            
            # Generate person-specific summary
            summary = self.ai_analyzer.generate_person_summary(analyzed_threads, person_name)
            
            # Store results
            self.last_threads = analyzed_threads
            
            # Speak the summary
            self.voice_interface.speak(summary)
            
            # Offer detailed breakdown
            if len(analyzed_threads) > 1:
                if self.voice_interface.confirm_action("Would you like me to go through each email thread in detail?"):
                    self.provide_detailed_thread_breakdown(analyzed_threads)
            
        except Exception as e:
            logger.error(f"Error handling person email summary: {e}")
            self.voice_interface.speak(f"I encountered an error while looking for emails from {person_name}. Please try again.")
    
    def handle_timeframe_email_summary(self, timeframe: str):
        """Handle email summary request for specific timeframe"""
        try:
            timeframe_readable = self.ai_analyzer._make_timeframe_readable(timeframe)
            self.voice_interface.speak(f"Getting your email summary for the {timeframe_readable}. Please wait.")
            print(f"📅 Fetching emails for timeframe: {timeframe}")
            
            # Get messages for timeframe
            messages = self.gmail_manager.get_messages_by_timeframe(timeframe)
            
            if not messages:
                self.voice_interface.speak(f"No emails found for the {timeframe_readable}.")
                return
            
            # Convert to threads
            threads = self.gmail_manager.get_threads_from_messages(messages)
            
            print(f"📧 Found {len(threads)} email threads for {timeframe}")
            
            # Analyze important threads
            self.voice_interface.speak("Analyzing your emails. This may take a moment.")
            
            # Analyze top threads by importance
            threads_to_analyze = sorted(threads, key=lambda x: x.importance_score, reverse=True)[:8]
            
            analyzed_threads = []
            for thread in threads_to_analyze:
                analyzed_thread = self.ai_analyzer.analyze_thread(thread)
                analyzed_threads.append(analyzed_thread)
            
            # Generate timeframe summary
            summary = self.ai_analyzer.generate_timeframe_summary(analyzed_threads, timeframe)
            
            # Store results
            self.last_threads = analyzed_threads
            
            # Speak the summary
            self.voice_interface.speak(summary)
            
            # Offer more details
            if len(analyzed_threads) > 0:
                if self.voice_interface.confirm_action("Would you like to hear about the most important email threads?"):
                    self.provide_important_threads_breakdown(analyzed_threads[:3])
            
        except Exception as e:
            logger.error(f"Error handling timeframe email summary: {e}")
            self.voice_interface.speak(f"I encountered an error while getting your email summary for the {timeframe_readable}. Please try again.")
    
    def handle_general_email_summary(self, timeframe: str = 'last_week'):
        """Handle general email summary request"""
        try:
            self.voice_interface.speak("Getting your general email summary. Please wait.")
            
            # Get messages for the timeframe
            messages = self.gmail_manager.get_messages_by_timeframe(timeframe, max_results=100)
            
            if not messages:
                self.voice_interface.speak("No recent emails found.")
                return
            
            # Convert to threads
            threads = self.gmail_manager.get_threads_from_messages(messages)
            
            # Analyze top threads
            threads_to_analyze = sorted(threads, key=lambda x: x.importance_score, reverse=True)[:10]
            
            self.voice_interface.speak("Analyzing your most important email threads.")
            
            analyzed_threads = []
            for thread in threads_to_analyze:
                analyzed_thread = self.ai_analyzer.analyze_thread(thread)
                analyzed_threads.append(analyzed_thread)
            
            # Generate comprehensive summary
            total_threads = len(threads)
            total_messages = sum(thread.message_count for thread in threads)
            unread_count = sum(1 for thread in threads if any(msg.is_unread for msg in thread.messages))
            
            summary_parts = [
                f"You have {total_messages} messages across {total_threads} email threads from the past week.",
                f"{unread_count} threads contain unread messages." if unread_count > 0 else "All your emails are read.",
            ]
            
            # Add top senders
            sender_counts = {}
            for thread in threads:
                sender_counts[thread.primary_sender] = sender_counts.get(thread.primary_sender, 0) + 1
            
            if sender_counts:
                top_sender = max(sender_counts, key=sender_counts.get)
                summary_parts.append(f"Most emails came from {top_sender}.")
            
            # Add important topics
            if analyzed_threads:
                summary_parts.append(f"Key topics include {analyzed_threads[0].subject}")
                if len(analyzed_threads) > 1:
                    summary_parts.append(f"and {analyzed_threads[1].subject}.")
            
            summary = " ".join(summary_parts)
            
            self.last_threads = analyzed_threads
            self.voice_interface.speak(summary)
            
            # Offer detailed breakdown
            if self.voice_interface.confirm_action("Would you like to hear about your most important email threads?"):
                self.provide_important_threads_breakdown(analyzed_threads[:3])
            
        except Exception as e:
            logger.error(f"Error handling general email summary: {e}")
            self.voice_interface.speak("I encountered an error while getting your email summary. Please try again.")
    
    def handle_important_emails(self):
        """Handle important emails request"""
        if not self.last_threads:
            self.voice_interface.speak("Let me first get your recent emails.")
            self.handle_general_email_summary()
            return
        
        important_threads = [thread for thread in self.last_threads if thread.importance_score > 1.0]
        
        if not important_threads:
            self.voice_interface.speak("No emails are marked as particularly important in your recent messages.")
            return
        
        count = min(3, len(important_threads))
        self.voice_interface.speak(f"Here are your {count} most important email threads:")
        
        self.provide_important_threads_breakdown(important_threads[:count])
    
    def provide_detailed_thread_breakdown(self, threads: List[EmailThread]):
        """Provide detailed breakdown of email threads"""
        for i, thread in enumerate(threads, 1):
            thread_summary = f"Thread {i}: {thread.subject}. From {thread.primary_sender}. {thread.summary}"
            
            if thread.action_items:
                thread_summary += f" Action items: {', '.join(thread.action_items[:2])}."
            
            self.voice_interface.speak(thread_summary)
            
            # Pause between threads and allow interruption
            if i < len(threads):
                if not self.voice_interface.confirm_action("Continue to next thread?"):
                    break
    
    def provide_important_threads_breakdown(self, threads: List[EmailThread]):
        """Provide breakdown of important threads"""
        for i, thread in enumerate(threads, 1):
            importance_desc = "high priority" if thread.importance_score > 2.0 else "important"
            
            thread_summary = f"{importance_desc} thread {i}: {thread.subject}. {thread.summary}"
            
            if thread.action_items:
                thread_summary += f" You may need to: {thread.action_items[0]}."
            
            self.voice_interface.speak(thread_summary)
    
    def handle_unclear_command(self, command: str):
        """Handle unclear or unrecognized commands"""
        help_response = """
        I didn't quite understand that command. Here are some examples of what you can ask me:
        
        - Summarize email thread from John
        - Summarize emails from Christine
        - Summarize emails in last 24 hours
        - Show me important emails
        - What are my action items
        - Help with email commands
        
        Please try one of these formats.
        """
        
        print(f"❓ Unclear command: {command}")
        self.voice_interface.speak("I didn't quite understand that. Let me tell you what I can help with.")
        self.voice_interface.speak(help_response)
    
    def handle_help_command(self):
        """Provide help information"""
        help_text = """
        I'm your Voice Gmail Assistant. Here's what I can help you with:
        
        For specific people: Say 'Summarize emails from' followed by their name, like 'Summarize emails from John'
        
        For time periods: Say 'Summarize emails in' followed by a time period, like 'Summarize emails in last 24 hours'
        
        For important emails: Say 'Show me important emails' or 'What are my urgent emails'
        
        I can also help you find action items and provide detailed breakdowns of email threads.
        
        What would you like to know about your emails?
        """
        
        self.voice_interface.speak(help_text)

def main():
    """Enhanced main function with better error handling"""
    try:
        print("🎤 Voice Gmail Assistant")
        print("=" * 50)
        
        # Check for required environment variables
        # if not openai_api_key:
        #     print("❌ Error: OPENAI_API_KEY environment variable not set")
        #     print("Please set your OpenAI API key in the .env file")
        #     return
        
        # Create and initialize assistant
        assistant = VoiceGmailAssistant()
        assistant.initialize()
        
        print("\n🎯 Voice Commands Examples:")
        print("• 'Summarize email thread from John'")
        print("• 'Summarize emails from Christine'") 
        print("• 'Summarize emails in last 24 hours'")
        print("• 'Show me important emails'")
        print("• 'Help with email commands'")
        print("• 'Quit' or Ctrl+C to exit")
        print("\n" + "=" * 50)
        
        # Run the assistant
        assistant.run()
        
    except Exception as e:
        logger.error(f"Error: {e}")
        print(f"❌ Error: {e}")
        print("\nTroubleshooting:")
        print("1. Make sure credentials.json is in the project directory")
        print("2. Check that OPENAI_API_KEY is set in your .env file")
        print("3. Ensure your microphone is working")
        print("4. Try running: pip install -r requirements.txt")

if __name__ == "__main__":
    main()