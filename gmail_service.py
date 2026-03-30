import base64
import logging
import os
import threading
from email.message import EmailMessage
from pathlib import Path

from google.auth.transport.requests import Request
from google.oauth2.credentials import Credentials
from google_auth_oauthlib.flow import InstalledAppFlow
from googleapiclient.discovery import build
from googleapiclient.errors import HttpError

from config import CREDENTIALS_FILE, GMAIL_LOG_FILE, GMAIL_SCOPES, TOKEN_FILE

logger = logging.getLogger(__name__)


def _configure_file_logging() -> None:
    path_str = (GMAIL_LOG_FILE or "").strip()
    if not path_str:
        return
    path = Path(path_str).expanduser()
    if path.parent != Path("."):
        path.parent.mkdir(parents=True, exist_ok=True)

    for h in logger.handlers:
        if isinstance(h, logging.FileHandler):
            return

    fh = logging.FileHandler(path, encoding="utf-8")
    fh.setLevel(logging.DEBUG)
    fh.setFormatter(
        logging.Formatter(
            "%(asctime)s %(levelname)s %(name)s: %(message)s",
            datefmt="%Y-%m-%d %H:%M:%S",
        )
    )
    logger.setLevel(logging.DEBUG)
    logger.addHandler(fh)
    logger.propagate = False


_configure_file_logging()


def _http_error_context(e: HttpError) -> str:
    status = getattr(e.resp, "status", None)
    return f"status={status} {e!s}"


def authenticate():
    """Load or create Gmail API credentials and return a Gmail service instance."""
    creds = None
    if os.path.exists(TOKEN_FILE):
        creds = Credentials.from_authorized_user_file(TOKEN_FILE, GMAIL_SCOPES)
        logger.debug("Loaded credentials from %s", TOKEN_FILE)
    if not creds or not creds.valid:
        if creds and creds.expired and creds.refresh_token:
            logger.info("Refreshing expired OAuth token")
            creds.refresh(Request())
        else:
            logger.info("Starting OAuth browser flow (no valid token)")
            flow = InstalledAppFlow.from_client_secrets_file(
                CREDENTIALS_FILE, GMAIL_SCOPES
            )
            creds = flow.run_local_server(port=0)
        with open(TOKEN_FILE, "w") as token:
            token.write(creds.to_json())
        logger.info("Wrote token to %s", TOKEN_FILE)
    return creds


def get_service():
    creds = authenticate()
    return build("gmail", "v1", credentials=creds)


_service = None
_api_lock = threading.Lock()


def _get_service():
    global _service
    if _service is None:
        logger.debug("Building Gmail API service client")
        _service = get_service()
    return _service


def search_emails(query: str, max_results: int = 10) -> list[dict]:
    """Search inbox using Gmail query syntax. Returns list of {id, subject, sender, snippet}."""
    service = _get_service()
    logger.info("search_emails query=%r max_results=%s", query, max_results)
    try:
        with _api_lock:
            resp = service.users().messages().list(
                userId="me", q=query, maxResults=max_results
            ).execute()
        messages = resp.get("messages", [])
        logger.debug("messages.list returned %s id(s)", len(messages))
        results = []
        for msg in messages:
            mid = msg["id"]
            logger.debug("messages.get metadata id=%s", mid)
            with _api_lock:
                detail = service.users().messages().get(
                    userId="me", id=mid, format="metadata",
                    metadataHeaders=["Subject", "From"]
                ).execute()
            headers = {h["name"]: h["value"] for h in detail.get("payload", {}).get("headers", [])}
            results.append({
                "id": mid,
                "subject": headers.get("Subject", ""),
                "sender": headers.get("From", ""),
                "snippet": detail.get("snippet", ""),
            })
        logger.info("search_emails done: %s result(s)", len(results))
        return results
    except HttpError as e:
        logger.warning("search_emails HttpError %s", _http_error_context(e))
        return [{"error": str(e)}]


def read_email(email_id: str) -> dict:
    """Fetch a full email by ID. Returns {id, subject, sender, date, body}."""
    service = _get_service()
    logger.info("read_email id=%s", email_id)
    try:
        with _api_lock:
            msg = service.users().messages().get(
                userId="me", id=email_id, format="full"
            ).execute()
        headers = {h["name"]: h["value"] for h in msg.get("payload", {}).get("headers", [])}
        body = _extract_body(msg.get("payload", {}))
        subj = headers.get("Subject", "")
        logger.info(
            "read_email ok id=%s subject=%r body_chars=%s",
            email_id,
            (subj[:80] + "…") if len(subj) > 80 else subj,
            len(body),
        )
        if not body:
            logger.debug("read_email id=%s: empty plain-text body (HTML-only or unusual MIME?)", email_id)
        return {
            "id": email_id,
            "subject": headers.get("Subject", ""),
            "sender": headers.get("From", ""),
            "date": headers.get("Date", ""),
            "body": body,
        }
    except HttpError as e:
        logger.warning("read_email HttpError id=%s %s", email_id, _http_error_context(e))
        return {"error": str(e)}


def _extract_body(payload: dict) -> str:
    """Recursively extract plain-text body from a Gmail message payload."""
    if payload.get("mimeType") == "text/plain" and payload.get("body", {}).get("data"):
        return base64.urlsafe_b64decode(payload["body"]["data"]).decode("utf-8", errors="replace")

    for part in payload.get("parts", []):
        text = _extract_body(part)
        if text:
            return text

    if payload.get("body", {}).get("data"):
        return base64.urlsafe_b64decode(payload["body"]["data"]).decode("utf-8", errors="replace")

    return ""


def send_email(to: str, subject: str, body: str) -> dict:
    """Send an email. Returns {id, labelIds} on success."""
    service = _get_service()
    logger.info("send_email to=%r subject=%r body_chars=%s", to, subject, len(body))
    try:
        message = EmailMessage()
        message.set_content(body)
        message["To"] = to
        message["Subject"] = subject
        encoded = base64.urlsafe_b64encode(message.as_bytes()).decode()
        with _api_lock:
            result = service.users().messages().send(
                userId="me", body={"raw": encoded}
            ).execute()
        logger.info("send_email ok message_id=%s", result.get("id"))
        return {"id": result["id"], "labelIds": result.get("labelIds", [])}
    except HttpError as e:
        logger.warning("send_email HttpError %s", _http_error_context(e))
        return {"error": str(e)}


def create_draft(to: str, subject: str, body: str) -> dict:
    """Create a draft email. Returns {id, message} on success."""
    service = _get_service()
    logger.info("create_draft to=%r subject=%r body_chars=%s", to, subject, len(body))
    try:
        message = EmailMessage()
        message.set_content(body)
        message["To"] = to
        message["Subject"] = subject
        encoded = base64.urlsafe_b64encode(message.as_bytes()).decode()
        with _api_lock:
            draft = service.users().drafts().create(
                userId="me", body={"message": {"raw": encoded}}
            ).execute()
        logger.info("create_draft ok draft_id=%s", draft.get("id"))
        return {"id": draft["id"], "message": draft.get("message", {})}
    except HttpError as e:
        logger.warning("create_draft HttpError %s", _http_error_context(e))
        return {"error": str(e)}


def list_labels() -> list[dict]:
    """List all Gmail labels. Returns list of {id, name}."""
    service = _get_service()
    logger.info("list_labels")
    try:
        with _api_lock:
            results = service.users().labels().list(userId="me").execute()
        labels = [{"id": l["id"], "name": l["name"]} for l in results.get("labels", [])]
        logger.info("list_labels ok count=%s", len(labels))
        return labels
    except HttpError as e:
        logger.warning("list_labels HttpError %s", _http_error_context(e))
        return [{"error": str(e)}]
