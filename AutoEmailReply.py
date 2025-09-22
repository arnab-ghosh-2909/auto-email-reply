import imaplib
import email
import smtplib
import time
import json
import re
import threading
import logging
from collections import deque
from typing import Dict, List, Any, Literal, TypedDict, Optional, Tuple
from contextlib import contextmanager
from dataclasses import dataclass
import config

import tkinter as tk
from tkinter import simpledialog, messagebox

# Streamlit live log
import streamlit as st

# LangGraph
from langgraph.graph import StateGraph, END

# Gemini
import google.generativeai as genai
from google.api_core.exceptions import ResourceExhausted

# ──────────────────────────────────────────────────────────
# Configuration
# ──────────────────────────────────────────────────────────

@dataclass
class EmailConfig:
    """Email and API configuration."""
    email_address: str = config.EMAIL
    app_password: str = config.APP_PASSWORD
    gemini_api_key: str = config.GEMINI_API_KEY
    imap_server: str = "imap.gmail.com"
    smtp_server: str = "smtp.gmail.com"
    smtp_port: int = 465
    requests_per_minute: int = 14  # Safety margin for Gemini free tier
    max_log_lines: int = 300
    fetch_interval: int = 10  # seconds

# ──────────────────────────────────────────────────────────
# Logging Setup
# ──────────────────────────────────────────────────────────

def setup_logging():
    """Configure logging for the application."""
    logging.basicConfig(
        level=logging.INFO,
        format='%(asctime)s - %(levelname)s - %(message)s',
        handlers=[
            logging.FileHandler('email_bot_detailed.log'),
            logging.StreamHandler()
        ]
    )
    return logging.getLogger(__name__)

logger = setup_logging()

# ──────────────────────────────────────────────────────────
# Streamlit UI
# ──────────────────────────────────────────────────────────

class StreamlitLogger:
    """Manages live logging to Streamlit interface."""
    
    def __init__(self, max_lines: int = 300):
        self.max_lines = max_lines
        self.log_file = "email_bot_detailed.log"
        self._setup_ui()
    
    def _setup_ui(self):
        """Initialize Streamlit UI components."""
        st.set_page_config(page_title="Email-Bot Log", page_icon="📧")
        st.title("📧 Auto-Email Agent — Live Log")
        
        # Add download button for logs
        if st.button("📥 Download Full Log"):
            try:
                with open(self.log_file, 'r') as f:
                    log_content = f.read()
                st.download_button(
                    label="Download email_bot_detailed.log",
                    data=log_content,
                    file_name="email_bot_detailed.log",
                    mime="text/plain"
                )
            except FileNotFoundError:
                st.error("Log file not found")
        
        self.log_container = st.empty()
        
        # Initialize session state
        if "log_lines" not in st.session_state:
            st.session_state.log_lines = []
    
    def log(self, message: str):
        """Log message to console, file, and Streamlit interface."""
        # Log to console
        logger.info(message)
        
        # Log to file with timestamp
        try:
            with open(self.log_file, 'a', encoding='utf-8') as f:
                timestamp = time.strftime('%Y-%m-%d %H:%M:%S')
                f.write(f"[{timestamp}] {message}\n")
        except Exception as e:
            logger.error(f"Failed to write to log file: {e}")
        
        # Update Streamlit display
        st.session_state.log_lines.append(str(message))
        st.session_state.log_lines = st.session_state.log_lines[-self.max_lines:]
        
        # Use text_area for better handling of long content
        log_text = "\n".join(st.session_state.log_lines)
        self.log_container.text_area(
            "Live Log", 
            value=log_text, 
            height=600,
            key=f"log_area_{len(st.session_state.log_lines)}"
        )

# ──────────────────────────────────────────────────────────
# Rate Limiting
# ──────────────────────────────────────────────────────────

class RateLimiter:
    """Thread-safe rate limiter for API calls."""
    
    def __init__(self, requests_per_minute: int):
        self.requests_per_minute = requests_per_minute
        self.request_window = deque()
        self.lock = threading.Lock()
    
    def wait_if_needed(self):
        """Wait if necessary to respect rate limits."""
        with self.lock:
            now = time.time()
            
            # Remove expired timestamps
            while self.request_window and now - self.request_window[0] > 60:
                self.request_window.popleft()
            
            # Wait if we've hit the limit
            if len(self.request_window) >= self.requests_per_minute:
                wait_time = 60 - (now - self.request_window[0])
                if wait_time > 0:
                    logger.warning(f"Rate limit reached. Waiting {wait_time:.1f} seconds...")
                    time.sleep(wait_time)
            
            # Record this request
            self.request_window.append(time.time())

# ──────────────────────────────────────────────────────────
# Gemini API Wrapper
# ──────────────────────────────────────────────────────────

class GeminiClient:
    """Wrapper for Gemini API with rate limiting and error handling."""
    
    def __init__(self, api_key: str, requests_per_minute: int = 14):
        genai.configure(api_key=api_key)
        self.model = genai.GenerativeModel(model_name="gemini-2.0-flash")
        self.rate_limiter = RateLimiter(requests_per_minute)
    
    def generate_content(self, prompt: str, retries: int = 3, delay: int = 15) -> str:
        """Generate content with rate limiting and retry logic."""
        for attempt in range(retries):
            try:
                self.rate_limiter.wait_if_needed()
                response = self.model.generate_content(prompt)
                return response.text.strip()
            
            except ResourceExhausted as e:
                logger.warning(f"Rate limit exceeded (attempt {attempt + 1}/{retries}): {e}")
                if attempt < retries - 1:
                    time.sleep(delay)
                    continue
                raise
            
            except Exception as e:
                logger.error(f"API error (attempt {attempt + 1}/{retries}): {e}")
                if attempt < retries - 1:
                    time.sleep(delay)
                    continue
                raise
        
        raise Exception(f"Failed to generate content after {retries} attempts")

# ──────────────────────────────────────────────────────────
# Email State
# ──────────────────────────────────────────────────────────

class EmailState(TypedDict):
    """Type definition for email processing state."""
    mail_id: str
    from_email: str
    subject: str
    body: str
    category: Optional[str]
    questions: Optional[List[Dict[str, Any]]]
    user_inputs: Optional[Dict[str, str]]
    reply: Optional[str]
    status: Literal[
        "fetched",
        "categorized", 
        "questions_extracted",
        "input_collected",
        "replied",
        "complete",
        "error"
    ]
    error: Optional[str]

# ──────────────────────────────────────────────────────────
# Email Client
# ──────────────────────────────────────────────────────────

class EmailClient:
    """IMAP/SMTP email client wrapper."""
    
    def __init__(self, config: EmailConfig):
        self.config = config
    
    @contextmanager
    def imap_connection(self):
        """Context manager for IMAP connections."""
        mail = None
        try:
            mail = imaplib.IMAP4_SSL(self.config.imap_server)
            mail.login(self.config.email_address, self.config.app_password)
            mail.select("inbox")
            yield mail
        finally:
            if mail:
                mail.close()
                mail.logout()
    
    @contextmanager
    def smtp_connection(self):
        """Context manager for SMTP connections."""
        smtp = None
        try:
            smtp = smtplib.SMTP_SSL(self.config.smtp_server, self.config.smtp_port)
            smtp.login(self.config.email_address, self.config.app_password)
            yield smtp
        finally:
            if smtp:
                smtp.quit()
    
    def fetch_unread_emails(self) -> List[Tuple[str, str, str, str]]:
        """Fetch unread emails from inbox."""
        emails = []
        
        try:
            with self.imap_connection() as mail:
                status, messages = mail.search(None, "UNSEEN")
                
                if status != "OK":
                    logger.warning("Failed to search for unread emails")
                    return emails
                
                for mail_id in messages[0].split():
                    try:
                        status, data = mail.fetch(mail_id, "(RFC822)")
                        if status == "OK":
                            email_data = self._parse_email(data, mail_id)
                            if email_data:
                                emails.append(email_data)
                    except Exception as e:
                        logger.error(f"Error parsing email {mail_id}: {e}")
                        continue
        
        except Exception as e:
            logger.error(f"Error fetching emails: {e}")
        
        return emails
    
    def _parse_email(self, data: List, mail_id: bytes) -> Optional[Tuple[str, str, str, str]]:
        """Parse email data into structured format."""
        for response_part in data:
            if isinstance(response_part, tuple):
                try:
                    msg = email.message_from_bytes(response_part[1])
                    from_email = msg.get("From", "")
                    subject = msg.get("Subject", "No Subject")
                    body = self._extract_body(msg)
                    
                    return (mail_id.decode(), from_email, subject, body)
                except Exception as e:
                    logger.error(f"Error parsing email message: {e}")
                    return None
        return None
    
    def _extract_body(self, msg: email.message.EmailMessage) -> str:
        """Extract plain text body from email message."""
        try:
            if msg.is_multipart():
                for part in msg.walk():
                    if part.get_content_type() == "text/plain":
                        payload = part.get_payload(decode=True)
                        if payload:
                            return payload.decode('utf-8', errors='ignore')
            else:
                payload = msg.get_payload(decode=True)
                if payload:
                    return payload.decode('utf-8', errors='ignore')
        except Exception as e:
            logger.error(f"Error extracting email body: {e}")
        
        return "Unable to extract email content"
    
    def send_reply(self, to_email: str, subject: str, reply_body: str):
        """Send reply email."""
        try:
            # Extract email address from "Name <email>" format
            parsed_email = email.utils.parseaddr(to_email)[1]
            if not parsed_email:
                raise ValueError(f"Invalid email address: {to_email}")
            
            with self.smtp_connection() as smtp:
                message = f"Subject: Re: {subject}\n\n{reply_body}"
                smtp.sendmail(self.config.email_address, parsed_email, message)
                logger.info(f"Reply sent to {parsed_email}")
        
        except Exception as e:
            logger.error(f"Error sending reply: {e}")
            raise

# ──────────────────────────────────────────────────────────
# User Input Handler
# ──────────────────────────────────────────────────────────

class UserInputHandler:
    """Handles user input collection via GUI dialogs."""
    
    @staticmethod
    def collect_answers(questions: List[Dict[str, Any]]) -> Dict[str, str]:
        """Collect answers to questions via GUI dialogs."""
        answers = {}
        
        try:
            root = tk.Tk()
            root.withdraw()  # Hide main window
            
            for question in questions:
                question_text = question.get("question_text", "")
                answer_type = question.get("answer_type", "input")
                options = question.get("options", [])
                
                if answer_type == "option" and options:
                    prompt = f"{question_text}\n\nOptions: {', '.join(options)}"
                else:
                    prompt = question_text
                
                answer = simpledialog.askstring("Input Required", prompt)
                answers[question_text] = answer or ""
            
            root.destroy()
        
        except Exception as e:
            logger.error(f"Error collecting user input: {e}")
            messagebox.showerror("Error", f"Failed to collect input: {e}")
        
        return answers

# ──────────────────────────────────────────────────────────
# Email Processing Nodes
# ──────────────────────────────────────────────────────────

class EmailProcessor:
    """Main email processing logic using LangGraph nodes."""
    
    def __init__(self, gemini_client: GeminiClient, email_client: EmailClient):
        self.gemini = gemini_client
        self.email_client = email_client
        self.input_handler = UserInputHandler()
    
    def categorize_email(self, state: EmailState) -> EmailState:
        """Categorize email to determine processing path."""
        try:
            prompt = self._build_categorization_prompt(state["body"])
            category = self.gemini.generate_content(prompt)
            
            # Validate category
            if category not in ["1", "2", "3"]:
                logger.warning(f"Invalid category returned: {category}")
                category = "2"  # Default to needs reply
            
            return {**state, "category": category, "status": "categorized"}
        
        except Exception as e:
            logger.error(f"Error categorizing email: {e}")
            return {**state, "status": "error", "error": str(e)}
    
    def extract_questions(self, state: EmailState) -> EmailState:
        """Extract questions needed for email reply."""
        if state["category"] != "3":
            return {**state, "questions": [], "status": "questions_extracted"}
        
        try:
            prompt = self._build_questions_prompt(state["body"])
            response = self.gemini.generate_content(prompt)
            questions = self._parse_questions_response(response)
            
            return {**state, "questions": questions, "status": "questions_extracted"}
        
        except Exception as e:
            logger.error(f"Error extracting questions: {e}")
            return {**state, "status": "error", "error": str(e)}
    
    def collect_user_input(self, state: EmailState) -> EmailState:
        """Collect user input for questions."""
        if state["category"] != "3" or not state.get("questions"):
            return {**state, "user_inputs": {}, "status": "input_collected"}
        
        try:
            answers = self.input_handler.collect_answers(state["questions"])
            return {**state, "user_inputs": answers, "status": "input_collected"}
        
        except Exception as e:
            logger.error(f"Error collecting user input: {e}")
            return {**state, "status": "error", "error": str(e)}
    
    def generate_reply(self, state: EmailState) -> EmailState:
        """Generate email reply based on category and inputs."""
        try:
            if state["category"] == "1":
                reply = "Thank you for your email. This has been acknowledged."
            elif state["category"] == "2":
                prompt = self._build_reply_prompt(state["body"])
                reply = self.gemini.generate_content(prompt)
            elif state["category"] == "3":
                prompt = self._build_reply_with_inputs_prompt(
                    state["body"], 
                    state.get("user_inputs", {})
                )
                reply = self.gemini.generate_content(prompt)
            else:
                reply = "Thank you for your email."
            
            return {**state, "reply": reply, "status": "replied"}
        
        except Exception as e:
            logger.error(f"Error generating reply: {e}")
            return {**state, "status": "error", "error": str(e)}
    
    def send_reply(self, state: EmailState) -> EmailState:
        """Send the generated reply."""
        if not state.get("reply"):
            logger.warning("No reply to send")
            return {**state, "status": "complete"}
        
        try:
            self.email_client.send_reply(
                state["from_email"],
                state["subject"], 
                state["reply"]
            )
            return {**state, "status": "complete"}
        
        except Exception as e:
            logger.error(f"Error sending reply: {e}")
            return {**state, "status": "error", "error": str(e)}
    
    # Prompt building methods
    def _build_categorization_prompt(self, body: str) -> str:
        return f"""
        Categorize this email into exactly one of these classes:
          1  No reply needed
          2  Reply needed — no additional user input required  
          3  Reply needed — additional user input required

        Return only the single number 1, 2, or 3.

        EMAIL:
        \"\"\"{body}\"\"\"
        """
    
    def _build_questions_prompt(self, body: str) -> str:
        return f"""
        You are generating follow-up questions that the user must answer before a reply can be drafted.

        • Output valid JSON only — no back-ticks, no markdown.
        • Do NOT wrap anything in square brackets or add explanatory text.
        • Follow exactly this schema:

          {{
            "questions": [
              {{
                "question_text": "...",          # string
                "answer_type": "option"|"input", # option → choose from list
                "options": ["..."]               # empty list for "input"
              }}
            ]
          }}

        ORIGINAL EMAIL:
        \"\"\"{body}\"\"\"
        """
    
    def _build_reply_prompt(self, body: str) -> str:
        return f"""
        Write a complete, professional reply to the email below.

        RULES:
        • Deliver a finished message ready to send.
        • Do NOT insert square-bracket placeholders such as [Your Name], [mention details], etc.
        • If key information is missing, either (a) propose one concrete suggestion, or (b) ask for that detail in a single, polite line.
        • Keep the tone friendly and concise.

        EMAIL:
        \"\"\"{body}\"\"\"
        """
    
    def _build_reply_with_inputs_prompt(self, body: str, user_inputs: Dict[str, str]) -> str:
        return f"""
        Draft a full, professional reply using the supplied answers.

        USER ANSWERS (JSON):
        {json.dumps(user_inputs, indent=2)}

        RULES:
        • Integrate the answers naturally.
        • No square-bracket placeholders or template cues.
        • If a required detail is missing from the answers, flag it in one polite sentence asking for clarification.
        • Provide a complete message ready to send.

        EMAIL:
        \"\"\"{body}\"\"\"
        """
    
    def _parse_questions_response(self, response: str) -> List[Dict[str, Any]]:
        """Parse questions from Gemini response."""
        try:
            # Extract JSON from response
            match = re.search(r'\{.*\}', response, re.DOTALL)
            if not match:
                logger.warning("No JSON found in questions response")
                return []
            
            parsed = json.loads(match.group())
            questions = parsed.get("questions", [])
            
            # Validate question structure
            validated_questions = []
            for q in questions:
                if isinstance(q, dict) and "question_text" in q:
                    validated_questions.append({
                        "question_text": q.get("question_text", ""),
                        "answer_type": q.get("answer_type", "input"),
                        "options": q.get("options", [])
                    })
            
            return validated_questions
        
        except json.JSONDecodeError as e:
            logger.error(f"Error parsing questions JSON: {e}")
            return []
        except Exception as e:
            logger.error(f"Unexpected error parsing questions: {e}")
            return []

# ──────────────────────────────────────────────────────────
# Router
# ──────────────────────────────────────────────────────────

def router(state: EmailState) -> str:
    """Route to next processing step based on current state."""
    status = state.get("status")
    category = state.get("category")
    
    if status == "error":
        logger.error(f"Email processing error: {state.get('error', 'Unknown error')}")
        return END
    
    if status == "categorized":
        return "extract_questions" if category == "3" else "generate_reply"
    
    if status == "questions_extracted":
        return "collect_input"
    
    if status == "input_collected":
        return "generate_reply"
    
    if status == "replied":
        return "send_reply"
    
    if status == "complete":
        return END
    
    return END

# ──────────────────────────────────────────────────────────
# Main Application
# ──────────────────────────────────────────────────────────

class EmailAutomationBot:
    """Main email automation application."""
    
    def __init__(self, config: EmailConfig):
        self.config = config
        self.streamlit_logger = StreamlitLogger(config.max_log_lines)
        self.gemini_client = GeminiClient(config.gemini_api_key, config.requests_per_minute)
        self.email_client = EmailClient(config)
        self.processor = EmailProcessor(self.gemini_client, self.email_client)
        self.graph = self._build_graph()
    
    def _build_graph(self) -> StateGraph:
        """Build the LangGraph processing workflow."""
        graph = StateGraph(EmailState)
        
        # Add nodes
        graph.add_node("categorize", self.processor.categorize_email)
        graph.add_node("extract_questions", self.processor.extract_questions)
        graph.add_node("collect_input", self.processor.collect_user_input)
        graph.add_node("generate_reply", self.processor.generate_reply)
        graph.add_node("send_reply", self.processor.send_reply)
        
        # Set entry point
        graph.set_entry_point("categorize")
        
        # Add conditional edges
        for node_name in ["categorize", "extract_questions", "collect_input", "generate_reply", "send_reply"]:
            graph.add_conditional_edges(node_name, router)
        
        return graph.compile()
    
    def process_single_email(self, email_data: Tuple[str, str, str, str]) -> EmailState:
        """Process a single email through the workflow."""
        mail_id, from_email, subject, body = email_data
        
        initial_state: EmailState = {
            "mail_id": mail_id,
            "from_email": from_email,
            "subject": subject,
            "body": body,
            "category": None,
            "questions": None,
            "user_inputs": None,
            "reply": None,
            "status": "fetched",
            "error": None
        }
        
        try:
            final_state = self.graph.invoke(initial_state)
            return final_state
        except Exception as e:
            logger.error(f"Error processing email: {e}")
            return {**initial_state, "status": "error", "error": str(e)}
    
    def run(self):
        """Main application loop."""
        self.streamlit_logger.log("🚀 Email Automation Bot started")
        
        while True:
            try:
                # Fetch unread emails
                emails = self.email_client.fetch_unread_emails()
                
                if emails:
                    self.streamlit_logger.log(f"📨 Found {len(emails)} unread email(s)")
                    
                    # Process each email
                    for email_data in emails:
                        final_state = self.process_single_email(email_data)
                        
                        # Log results
                        subject = final_state.get("subject", "Unknown Subject")
                        category = final_state.get("category", "Unknown")
                        status = final_state.get("status", "Unknown")
                        
                        self.streamlit_logger.log(f"✅ Processed: {subject}")
                        self.streamlit_logger.log(f"   From: {final_state.get('from_email', 'Unknown')}")
                        self.streamlit_logger.log(f"   Category: {category}")
                        self.streamlit_logger.log(f"   Status: {status}")
                        
                        # Log the complete original email body
                        self.streamlit_logger.log("   Original Email:")
                        self.streamlit_logger.log("   " + "-" * 50)
                        self.streamlit_logger.log(f"   {final_state.get('body', 'No content')}")
                        self.streamlit_logger.log("   " + "-" * 50)
                        
                        # Log questions if any
                        if final_state.get("questions"):
                            self.streamlit_logger.log("   Questions Asked:")
                            for i, question in enumerate(final_state["questions"], 1):
                                self.streamlit_logger.log(f"   {i}. {question.get('question_text', '')}")
                                if question.get("options"):
                                    self.streamlit_logger.log(f"      Options: {', '.join(question['options'])}")
                        
                        # Log user inputs if any
                        if final_state.get("user_inputs"):
                            self.streamlit_logger.log("   User Inputs:")
                            for question, answer in final_state["user_inputs"].items():
                                self.streamlit_logger.log(f"   Q: {question}")
                                self.streamlit_logger.log(f"   A: {answer}")
                        
                        # Log the complete reply
                        if final_state.get("reply"):
                            self.streamlit_logger.log("   Complete Reply:")
                            self.streamlit_logger.log("   " + "-" * 50)
                            self.streamlit_logger.log(f"   {final_state['reply']}")
                            self.streamlit_logger.log("   " + "-" * 50)  # Separator line
                        
                        if final_state.get("error"):
                            self.streamlit_logger.log(f"   Error: {final_state['error']}")
                        
                        # Add separator between emails
                        self.streamlit_logger.log("=" * 80)
                        self.streamlit_logger.log("")  # Empty line for spacing
                else:
                    self.streamlit_logger.log("📭 No unread emails found")
                
                # Wait before next check
                time.sleep(self.config.fetch_interval)
            
            except KeyboardInterrupt:
                self.streamlit_logger.log("🛑 Stopping email automation bot")
                break
            except Exception as e:
                logger.error(f"Unexpected error in main loop: {e}")
                self.streamlit_logger.log(f"❌ Error: {e}")
                time.sleep(self.config.fetch_interval)

# ──────────────────────────────────────────────────────────
# Entry Point
# ──────────────────────────────────────────────────────────

def main():
    """Application entry point."""
    config = EmailConfig()
    bot = EmailAutomationBot(config)
    bot.run()

if __name__ == "__main__":
    main()