/**
 * Google Apps Script Gmail webhook for the Global CI Leader app.
 * Streamlit Cloud blocks SMTP (465/587) but allows HTTPS (443), so the app POSTs
 * JSON here and this script sends the mail from YOUR Gmail account.
 *
 * Setup:
 *  1. Go to https://script.google.com -> New project -> paste this file.
 *  2. (Optional) set SHARED_SECRET below, and the same value as GMAIL_MCP_TOKEN in Streamlit secrets.
 *  3. Deploy -> New deployment -> type "Web app"
 *       Execute as: Me      Who has access: Anyone
 *     Authorize the Gmail permission prompt when asked.
 *  4. Copy the Web app URL (ends in /exec) into Streamlit Cloud -> Settings -> Secrets:
 *       GMAIL_WEBHOOK_URL = "https://script.google.com/macros/s/XXXX/exec"
 */
var SHARED_SECRET = ""; // optional; if set, requests must send "Authorization: Bearer <secret>"

// Health check: open the /exec URL in a private window; you should see {"ok":true,...}.
function doGet() {
  return out({ ok: true, service: "gmail-webhook" });
}

function doPost(e) {
  try {
    var data = JSON.parse(e.postData.contents);
    if (SHARED_SECRET) {
      // Apps Script cannot read headers, so the app also sends the token in the body.
      if ((data.token || "") !== SHARED_SECRET) {
        return out({ ok: false, error: "unauthorized" });
      }
    }
    if (!data.to || data.to.indexOf("@") < 0) {
      return out({ ok: false, error: "invalid recipient" });
    }
    GmailApp.sendEmail(data.to, data.subject || "Global CI Leader Prep Playbook", data.body || "", {
      htmlBody: data.html || undefined,
      name: "Global CI Studio",
    });
    return out({ ok: true });
  } catch (err) {
    return out({ ok: false, error: String(err) });
  }
}

function out(obj) {
  return ContentService.createTextOutput(JSON.stringify(obj)).setMimeType(ContentService.MimeType.JSON);
}
