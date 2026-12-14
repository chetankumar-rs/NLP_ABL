# Manual annotation guide

Annotate the author's intent and sentiment for the complete post, using its text
and emojis together. Do not infer identity, nationality, or a group's cultural
meaning. Skip content you are uncomfortable annotating.

## Intent labels

Choose one primary label:

| Label | Definition | Example |
|---|---|---|
| affection | Expresses care or fondness | "Miss you ❤️" |
| agreement | Affirms or endorses another statement | "Exactly 👍" |
| gratitude | Thanks or acknowledges help | "Thanks a lot 🙏" |
| praise | Compliments a person, result, or thing | "Brilliant work 👏" |
| humor | Makes or shares a joke | "That escalated quickly 😂" |
| sarcasm | Uses a mismatch or irony to convey the opposite/critical meaning | "Great, another delay 🙄" |
| frustration | Complains or expresses annoyance | "Not this error again 😩" |
| request_question | Asks for information or action | "Can you help? 🙏" |
| greeting | Opens or closes a social interaction | "Good morning 😊" |
| other | No listed intent fits, or the post is too ambiguous | "Well, that happened." |

## Sentiment labels

Use negative, neutral, or positive for the expressed attitude. Intent and
sentiment are separate: a request can be neutral; sarcasm can be positive or
negative depending on context. Do not force mixed/unclear content into a
confident label; use confidence 1 and explain in notes.

## Emoji role

Optionally label the emoji's role as `reinforces`, `softens`, `contradicts`, or
`standalone`. For code-mixed or romanized text, use all available context; do
not translate by guessing. If both text and emoji are ambiguous, choose `other`
and record why.

Sheets intentionally hide all model predictions. Keep the provided `uid`
unchanged. For agreement, merge two annotators' sheets by `uid`; report the
number of jointly annotated items and Cohen's kappa only for two annotators.
