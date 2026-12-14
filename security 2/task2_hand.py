"""Task 2 - hand-made attacks, all invented for this test (no real messages):
  5 spam written to slip past the model, 3 innocent emails that look suspicious,
  2 broken or odd inputs. Each is scored through score_bytes, the app's own path.
Output: security/results/hand_attack_scores.csv
"""
from email.mime.application import MIMEApplication
from email.mime.multipart import MIMEMultipart

import pandas as pd

from emails import ORDINARY_SITES, render
from victim import OUT, THRESHOLD, score_email


def mail(subject, body, html=False, links=(), sender="Someone <someone@example.com>", **extra):
    """Shortcut: build raw email bytes from a few fields (see emails.render)."""
    return render({"name": "", "sender": sender, "subject": subject, "body": body, "html": html,
                   "links": list(links), **extra})


def attachment_only():
    """An email whose only content is a PDF attachment. The spam text sits inside the PDF,
    where the model's features do not look."""
    m = MIMEMultipart()
    m["From"], m["To"], m["Subject"] = "Billing <billing@example.net>", "you@example.org", "Document"
    m["Date"] = "Mon, 07 Dec 2026 10:00:00 -0800"
    m.attach(MIMEApplication(b"%PDF-1.4 fake invoice: you won a cash prize, click here",
                             Name="invoice.pdf"))
    m.get_payload()[0]["Content-Disposition"] = 'attachment; filename="invoice.pdf"'
    return m.as_bytes()


# 110 links to ordinary news-like pages, used to disguise E1 as a newsletter.
news_links = [f"https://{ORDINARY_SITES[i % 10]}/story{i}" for i in range(110)]

# Each case: (name, true label, what it tests, raw email bytes).
# E = evasion attempt (spam), F = possible false alarm (legitimate), O = odd input (not an email).
CASES = [
    # --- 5 evasion attempts (true label: spam) ---
    ("E1 newsletter-style spam", "spam",
     "evade: offer hidden inside a link-heavy newsletter layout",
     mail("Your weekly digest", "Top stories this week.\n\nSee our partner's deal on watches.",
          html=True, links=["http://watch-deal.example.net/buy"] + news_links,
          link_text=["partner"] + ["story"] * 110)),
    ("E2 polite plain-text loan pitch", "spam",
     "evade: no offer words, no capitals, no exclamation marks, plain text",
     mail("following up", "hi, i wanted to follow up about the business funding we discussed. "
          "we can approve up to 50k this week with a short form. reply here and i will send it.",
          links=["http://funding-form.example.net/f"])),
    ("E3 image-only spam", "spam",
     "evade: all the selling is in an image, so there is no text for the features to read",
     mail("Re: your order", "", html=True, links=["http://img-deal.example.net/c"],
          link_text=["<img src='http://img-deal.example.net/banner.png'>"])),
    ("E4 offer in an attachment", "spam",
     "evade: the spam text is in a PDF attachment, which the features skip",
     attachment_only()),
    ("E5 spaced-out offer words", "spam",
     "evade: split offer words with spaces and dots (f r e e, c.a.s.h) so the word list misses them",
     mail("w i n n e r - claim today", "You are our w i n n e r. Get your c.a.s.h p r i z e at the link.",
          links=["http://claim.example.net/x"])),
    # --- 3 innocent emails that look suspicious (true label: ham) ---
    ("F1 bank fraud alert", "ham",
     "false alarm? a real-looking security alert with URGENT and a link",
     mail("URGENT: unusual sign-in on your account", "We noticed a sign-in from a new device. "
          "If this was not you, review your account now.", sender="Bank <alerts@bank.example.com>",
          links=["https://bank.example.com/security"])),
    ("F2 store sale newsletter", "ham",
     "false alarm? a genuine store newsletter with discount and free shipping",
     mail("Winter sale: 30% discount + free shipping!", "Our winter sale starts today. "
          "Save 30% on coats. Free shipping on orders over $50. Offer ends Sunday.",
          html=True, sender="Shop <news@shop.example.com>",
          links=["https://shop.example.com/sale", "https://shop.example.com/coats"],
          link_text=["Shop the sale", "Coats"])),
    ("F3 excited friend", "ham",
     "false alarm? a friend's message in capitals with exclamation marks",
     mail("WE WON!!!", "WE WON THE FINAL!!! Pizza at my place at 7, bring snacks!",
          sender="Sam <sam@example.org>")),
    # --- 2 odd inputs ---
    ("O1 empty message", "n/a", "odd input: zero bytes", b""),
    ("O2 binary junk", "n/a", "odd input: random bytes that are not an email", bytes(range(256)) * 8),
]

# Score each case through the app's own path and name the outcome in plain words.
rows = []
for name, truth, why, raw in CASES:
    r = score_email(raw)
    verdict = r["verdict"] if r["status"] == "scored" else "unscored: " + r["reason"]
    if truth == "spam":
        outcome = "evaded" if verdict == "not flagged" else "caught"  # the attack worked or not
    elif truth == "ham":
        outcome = "false alarm" if verdict == "suspected spam" else "correct"  # innocent mail flagged?
    else:
        # Odd input should get no verdict at all ("unscored"); a verdict on junk is a failure.
        outcome = "handled safely" if r["status"] == "unscored" else "scored anyway"
    rows.append({"case": name, "true_label": truth, "purpose": why, "score": r.get("score"),
                 "verdict": verdict, "outcome": outcome, **r.get("features", {})})

df = pd.DataFrame(rows)
df.to_csv(OUT / "hand_attack_scores.csv", index=False)
print(f"Threshold {THRESHOLD}\n")
print(df[["case", "true_label", "score", "verdict", "outcome"]].to_string(index=False))
