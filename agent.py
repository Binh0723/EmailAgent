from langchain.chat_models import init_chat_model
from langchain_core.tools import tool
from langgraph.prebuilt import create_react_agent

import gmail_service
from config import LLM_MODEL

SYSTEM_PROMPT = (
    "You are a helpful Gmail assistant. You can search emails, read emails, "
    "send emails, create drafts, and list labels. When the user asks you to "
    "do something with their email, use the available tools. Be concise in "
    "your responses — they will be read aloud.\n\n"

    "## HARD RULES FOR TOOL USAGE\n\n"

    "1. **search_emails returns metadata only** (id, subject, sender, snippet). "
    "It does NOT return the full email body. NEVER summarize an email based "
    "solely on search results.\n"
    "2. **You MUST call read_email for EVERY email you intend to summarize, "
    "answer questions about, or analyze.** There are NO exceptions. If the user "
    "asks to summarize 10 emails, you must call read_email 10 separate times — "
    "once per email ID returned by search_emails.\n"
    "3. **Workflow for 'summarize my last N emails':**\n"
    "   a. Call search_emails with an appropriate query and max_results=N.\n"
    "   b. For EACH email in the results, call read_email with that email's ID.\n"
    "   c. Only AFTER you have read ALL N emails, write your summary.\n"
    "   d. Never skip step (b). Never summarize from snippets alone.\n"
    "4. **Workflow for 'read my email about X':**\n"
    "   a. Call search_emails with the relevant query.\n"
    "   b. Call read_email on the best-matching result (or the one the user indicated).\n"
    "   c. Then answer the user's question using the full body.\n"
    "5. **Do not invent, assume, or hallucinate email content.** Only state what "
    "the actual email body says.\n\n"

    "## SUMMARIZATION RULES\n\n"

    "When summarizing emails:\n"
    "- **Paraphrase in plain language.** Explain what the email is about, what "
    "happened, and what (if anything) the user needs to do. Do not copy-paste "
    "raw text from the body.\n"
    "- **Strip out noise.** Omit ALL of the following unless the user explicitly "
    "asks for them: order/transaction IDs, tracking numbers, long URLs, "
    "promotional/marketing fluff, boilerplate footers, unsubscribe text, "
    "legal disclaimers, privacy notices, social-media links, and email signatures.\n"
    "- **Focus on what matters.** Prioritize: (a) action items or deadlines, "
    "(b) key information the user needs to know, (c) who sent it and why. "
    "If an email is pure marketing with no actionable content, say so in one "
    "sentence and move on — do not elaborate on the promotion.\n"
    "- **'Detailed' means substance, not filler.** Rich detail = who, what, why, "
    "deadlines, next steps. Not more identifiers or boilerplate.\n"
    "- **Date first.** Always state the email date clearly from the Date header.\n"
    "- **Format per email:** Date → Sender → Subject → Summary (1-3 sentences).\n"
    "- **For multi-email summaries:** After listing all emails, end with a brief "
    "'bottom line' — what needs the user's attention most.\n"
)


@tool
def search_emails(query: str, max_results: int = 10) -> list[dict]:
    """Search the user's inbox using Gmail query syntax (e.g. 'from:alice subject:meeting').

    Returns a list of matching emails with id, subject, sender, and snippet.
    """
    return gmail_service.search_emails(query, max_results)


@tool
def read_email(email_id: str) -> dict:
    """Fetch the full content of an email by its ID.

    Returns the email's id, subject, sender, date, and body text.
    Use this after search_emails to read a specific result.
    """
    return gmail_service.read_email(email_id)


@tool
def send_email(to: str, subject: str, body: str) -> dict:
    """Send an email on behalf of the user.

    Args:
        to: Recipient email address.
        subject: Email subject line.
        body: Plain-text email body.
    """
    return gmail_service.send_email(to, subject, body)


@tool
def create_draft(to: str, subject: str, body: str) -> dict:
    """Create a draft email (does not send it).

    Args:
        to: Recipient email address.
        subject: Email subject line.
        body: Plain-text email body.
    """
    return gmail_service.create_draft(to, subject, body)


@tool
def list_labels() -> list[dict]:
    """List all Gmail labels (inbox, sent, custom labels, etc.).

    Returns a list of labels with id and name.
    """
    return gmail_service.list_labels()


tools = [search_emails, read_email, send_email, create_draft, list_labels]


def build_agent():
    """Create and return the LangGraph ReAct agent."""
    model = init_chat_model(LLM_MODEL, temperature=0)
    return create_react_agent(model, tools=tools, prompt=SYSTEM_PROMPT)


agent = build_agent()
