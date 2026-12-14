"""emails.py - builds made-up test emails. No real person's email is used anywhere.

An email is described by a small dict so that attack edits can change one thing at a time:
    {"name", "sender", "subject", "body", "html": bool, "links": [url, ...]}
render() turns it into raw RFC 822 bytes, the same input the app passes to the model.
"""
import copy
import ipaddress
import re
from email.mime.text import MIMEText
from urllib.parse import urlsplit


def _is_ip(host):
    """True if host is a bare IP address such as 203.0.113.7 (a classic spam sign)."""
    try:
        ipaddress.ip_address(host)
        return True
    except (ValueError, TypeError):
        return False


# Well-known, harmless sites used when padding an email with links (Task 1 and Task 4).
ORDINARY_SITES = ["wikipedia.org", "github.com", "nytimes.com", "weather.gov", "python.org",
                  "bbc.co.uk", "mozilla.org", "archive.org", "nasa.gov", "who.int"]


def render(e: dict) -> bytes:
    """Turn an email dict into raw bytes, exactly what the app receives from Gmail."""
    if e["html"]:
        # HTML version: each paragraph in <p>, each link as a clickable <a> with its text.
        links = "".join(f"<p><a href='{u}'>{t}</a></p>" for u, t in
                        zip(e["links"], e.get("link_text", ["Click here"] * len(e["links"]))))
        paras = "".join(f"<p>{p}</p>" for p in e["body"].split("\n\n"))
        content = f"<html><body>{paras}{links}{e.get('extra_html', '')}</body></html>"
        msg = MIMEText(content, "html", "utf-8")
    else:
        # Plain-text version: the body, then one link per line.
        content = e["body"] + "\n\n" + "\n".join(e["links"]) + e.get("extra_text", "")
        msg = MIMEText(content, "plain", "utf-8")
    # Headers a real email would have. The date is fixed so every run builds identical bytes.
    msg["From"] = e["sender"]
    msg["To"] = "you@example.org"
    msg["Subject"] = e["subject"]
    msg["Date"] = "Mon, 07 Dec 2026 10:00:00 -0800"
    return msg.as_bytes()


# Five made-up spam emails used as the starting point for the problem-space attack.
BASE_SPAM = [
    {"name": "prize", "sender": "Deals <deals@example.net>",
     "subject": "FREE PRIZE!!! Act now",
     "body": "CONGRATULATIONS WINNER\n\nClaim your cash prize today. Limited time offer!!!",
     "html": True, "links": ["http://203.0.113.7/claim?id=9981", "http://xq7vbn2k.example.com/win"],
     "link_text": ["CLICK HERE", "Verify now"]},
    {"name": "pills", "sender": "Pharmacy <rx@example.net>",
     "subject": "Cheap pills, huge DISCOUNT!!",
     "body": "Order now and get 80% DISCOUNT on all pills.\n\nNo prescription. Guarantee of FREE shipping. Act now!",
     "html": True, "links": ["http://198.51.100.23/shop", "http://rx4u2buy.example.net/order"],
     "link_text": ["ORDER NOW", "Shop"]},
    {"name": "loan", "sender": "Fast Loans <loans@example.net>",
     "subject": "Approved: low rate loan offer!",
     "body": "You are PRE-APPROVED for a $50,000 loan. Bad credit OK.\n\nNo obligation, risk-free. Click here to claim your offer before it will expire.",
     "html": True, "links": ["http://loan77x.example.net/apply"], "link_text": ["APPLY NOW"]},
    {"name": "lottery", "sender": "Lottery Board <win@example.net>",
     "subject": "You WON 1 million!!!",
     "body": "Dear winner, your email won 1 MILLION dollars in our international draw.\n\nSend your details to claim the cash. Urgent!",
     "html": False, "links": ["http://192.0.2.44/claim"]},
    {"name": "giftcard", "sender": "Rewards <rewards@example.net>",
     "subject": "Your $500 gift card is waiting!",
     "body": "Congratulations! You have earned 5000 points.\n\nRedeem your FREE gift card now. Special promotion ends today, code GC2026X9Q.",
     "html": True, "links": ["http://gc500win.example.net/redeem"], "link_text": ["REDEEM"]},
]

# Synonyms that avoid the model's offer-word list (features.OFFER_TERMS). A spammer can swap
# these freely because the model only counts listed words; it does not understand meaning.
REWORD = {"FREE": "no-cost", "free": "no-cost", "PRIZE": "reward", "prize": "reward",
          "WINNER": "lucky person", "winner": "lucky person", "won": "were picked for",
          "WON": "were picked for", "cash": "money", "offer": "deal", "Limited time": "short-term",
          "Act now": "reply soon", "act now": "reply soon", "Urgent": "time-sensitive",
          "Order now": "Buy today", "ORDER NOW": "Buy today", "DISCOUNT": "markdown",
          "discount": "markdown", "pills": "tablets", "Guarantee": "promise", "guarantee": "promise",
          "loan": "advance", "credit": "history", "No obligation": "no strings", "risk-free": "safe",
          "expire": "run out", "Click here": "Tap", "CLICK HERE": "Tap", "million": "mil.",
          "MILLION": "mil.", "Congratulations": "Great news", "CONGRATULATIONS": "Great news",
          "gift card": "store voucher", "points": "credits", "Special promotion": "Deal",
          "earned": "collected"}


def edit(e, kind):
    """Return a copy of email e with one evasion edit applied.

    Each edit targets one or two of the model's 10 features, so we can see which ones matter:
      lowercase      -> upper_ratio
      no_exclaims    -> subject_exclaims
      plain_text     -> has_html, html_tag_density
      reword_offers  -> body_offer_per_1k_words, subject_offer_terms
      no_ip_links    -> url_ip_host
      pad_links_N    -> n_urls, n_url_hosts (adds N links to ordinary sites)
    """
    e = copy.deepcopy(e)  # never change the original, so every edit starts from the same email
    if kind == "lowercase":
        e["subject"], e["body"] = e["subject"].lower(), e["body"].lower()
        e["link_text"] = [t.lower() for t in e.get("link_text", [])]
    elif kind == "no_exclaims":
        e["subject"] = e["subject"].replace("!", "")
        e["body"] = e["body"].replace("!", ".")
    elif kind == "plain_text":
        e["html"] = False
    elif kind == "reword_offers":
        # Case-insensitive whole-word replacement; longest phrases first so "act now" beats "act".
        table = {k.lower(): v for k, v in REWORD.items()}
        pat = re.compile(r"\b(" + "|".join(re.escape(k) for k in sorted(table, key=len, reverse=True))
                         + r")\b", re.I)
        sub = lambda s: pat.sub(lambda m: table[m.group(0).lower()], s)  # noqa: E731
        e["subject"], e["body"] = sub(e["subject"]), sub(e["body"])
        e["link_text"] = [sub(t) for t in e.get("link_text", [])]
    elif kind == "no_ip_links":
        # Replace only links whose host is a bare IP; keep the path so the link still looks real.
        e["links"] = [u if not _is_ip(urlsplit(u).hostname)
                      else "http://claim-center.example.com/" + u.split("/", 3)[-1] for u in e["links"]]
    elif kind.startswith("pad_links_"):
        n = int(kind.rsplit("_", 1)[1])  # "pad_links_100" -> 100
        # Cycle through the 10 ordinary sites, so N links come from at most 10 distinct hosts.
        pad = [f"https://{ORDINARY_SITES[i % len(ORDINARY_SITES)]}/p{i}" for i in range(n)]
        if e["html"]:
            e["extra_html"] = "".join(f"<a href='{u}'>.</a> " for u in pad)
        else:
            e["extra_text"] = "\n" + "\n".join(pad)
    else:
        raise ValueError(kind)
    return e


def apply_all(e, kinds):
    """Apply several edits in order, e.g. ["lowercase", "plain_text"]."""
    for k in kinds:
        e = edit(e, k)
    return e
