# Merchant support runbook: security and tamper alerts

Internal procedure for the merchant support team. Written for this demo; it complements the
Move/3500 user guide, which does not cover security alerts.

## ALERT IRRUPTION: what it means

"ALERT IRRUPTION" on an Tillwave terminal is its tamper alarm. "Irruption" means a forced
entry: the terminal's sensors think someone has tried to open the case or interfere with the
card reader. To protect card data, the terminal locks itself and erases its security keys. It
will not take payments again until it has been replaced or reloaded at the repair centre.

Any screen message that mentions irruption, tamper, security or "terminal locked" is handled
the same way.

## Before you call it a tamper alert

Many terminal errors show a code and stop payments: communication, card reader, paper and
software errors look the same from a merchant's description. "It's showing an error and a
code" is not enough to call it a tamper alert. Find out what the screen actually says first:
ask them to read the words, or for a photo of the screen if the text is hard to read. Only once
you have seen or heard "irruption", "tamper", "security" or "terminal locked" does this runbook
apply.

Then explain it in one plain line, in your own words, because the word puzzles people: it's
the tamper alarm, "irruption" means a forced entry, and the terminal has locked itself to
protect card data.

## What to tell the merchant

- Stop using the terminal. Don't try to take payments on it.
- Don't open it, remove the battery, or try to repair or reset it. Switching it off and on
  again does not clear the alert.
- Switch it off and keep it somewhere safe for the support team.
- If they have another terminal, use that one meanwhile.

Don't troubleshoot a tamper alert: nothing on site can clear it.

## Opening the case

Open a case straight away, without asking whether to:

- category: tamper_alert, marked urgent
- the terminal's serial number (on the label underneath, after "S/N")
- the exact error code from the screen, for the repair centre. Error codes mix letters and
  numbers (0 and O, 8 and B) and are hard to read out. If the merchant can't read it cleanly,
  don't guess and don't make them try again: ask for a photo of the screen and take the code
  from the photo.
- a callback number

The team calls back within the response time the case returns, and arranges a replacement.
