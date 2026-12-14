import pandas as pd

from emolingua.analysis.crosslingual import js_divergence
from emolingua.analysis.emoji_stats import emoji_cooccurrence, emoji_frequency
from emolingua.data.emoji_utils import extract_emojis, normalise_text
from emolingua.data.lid import detect_language, detect_script
from emolingua.data.preprocess import preprocess_records
from emolingua.evaluation.annotation import make_annotation_sheet
from emolingua.evaluation.metrics import evaluate_predictions


def test_emoji_extraction_preserves_grapheme_sequences_and_excludes_emoticons():
    text = "Family 👨‍👩‍👧‍👦 flag 🇮🇳 skin 👍🏽 keycap 1️⃣ :)"
    values = [item["emoji"] for item in extract_emojis(text)]
    assert values == ["👨‍👩‍👧‍👦", "🇮🇳", "👍🏽", "1️⃣"]
    assert "👨‍👩‍👧‍👦" in normalise_text(text)
    assert detect_script("ಕನ್ನಡ") == "kannada"
    assert detect_script("ನಮಸ್ಕಾರ Hello") == "mixed"
    assert detect_language("ನಮಸ್ಕಾರ Hello") == "kn"


def test_unmapped_numeric_labels_are_not_assumed_to_be_sentiment():
    records, _ = preprocess_records(
        pd.DataFrame({"text": ["A sufficiently long sentence"], "lang": ["en"], "label": [0]}),
        near_deduplicate=False,
    )
    assert records.loc[0, "sent_gold"] is None
    assert records.loc[0, "sent_gold_orig"] == 0


def test_preprocessing_maps_gold_separately_and_assigns_stable_splits():
    source = pd.DataFrame(
        {
            "text": ["Good day 😊", "Bad day 😢", "Fine, thanks 🙂", "Good day 😊"],
            "lang": ["en", "en", "en", "en"],
            "sent_gold_orig": ["positive", "negative", "neutral", "positive"],
            "sent_pred": ["negative", "positive", "positive", "negative"],
        }
    )
    first, card = preprocess_records(source, near_deduplicate=False)
    second, _ = preprocess_records(source, near_deduplicate=False)
    assert len(first) == 3
    assert first["sent_gold"].tolist() == ["positive", "negative", "neutral"]
    assert first["sent_pred"].tolist() == ["negative", "positive", "positive"]
    assert first["sent_gold_source"].tolist() == ["dataset_gold"] * 3
    assert first["uid"].tolist() == second["uid"].tolist()
    assert set(first["split"]) <= {"train", "val", "test"}
    assert card["rows_before"] == 4
    assert first["n_emoji"].sum() == 3


def test_frequency_and_npmi_are_document_based():
    records, _ = preprocess_records(
        pd.DataFrame(
            {
                "text": ["Hello 😀 😀 😁", "Again 😀 😁", "Only 😁"],
                "lang": ["en", "en", "en"],
            }
        ),
        near_deduplicate=False,
    )
    frequency = emoji_frequency(records, top_k=10)
    joy = frequency.loc[frequency["emoji"].eq("😀")].iloc[0]
    assert joy["count"] == 3
    assert joy["doc_freq"] == 2
    cooccurrence = emoji_cooccurrence(records, kind="emoji", min_count=1)
    pair = cooccurrence.loc[
        (cooccurrence["a"] == "😀") & (cooccurrence["b"] == "😁")
    ].iloc[0]
    assert pair["count"] == 2


def test_js_divergence_and_metrics_do_not_invent_missing_evaluation():
    assert js_divergence({"positive": 1.0}, {"positive": 1.0}) == 0.0
    missing = evaluate_predictions(pd.DataFrame({"sent_gold": [None], "sent_pred": ["positive"]}))
    assert missing["n"] == 0
    assert "No rows" in missing["message"]
    measured = evaluate_predictions(
        pd.DataFrame(
            {
                "sent_gold": ["negative", "neutral", "positive"],
                "sent_pred": ["negative", "neutral", "positive"],
            }
        )
    )
    assert measured["accuracy"] == 1.0
    assert measured["macro_f1"] == 1.0
    assert 0.0 <= measured["macro_f1_ci95"][0] <= measured["macro_f1_ci95"][1] <= 1.0


def test_annotation_sheet_is_blind_and_stratified_by_language():
    records, _ = preprocess_records(
        pd.DataFrame(
            {
                "text": [f"Message {index} 😊" for index in range(10)],
                "lang": ["en"] * 8 + ["hi"] * 2,
                "sent_gold_orig": ["positive"] * 10,
                "sent_pred": ["negative"] * 10,
            }
        ),
        near_deduplicate=False,
    )
    sheet = make_annotation_sheet(records, n=5)
    assert len(sheet) == 5
    assert {"uid", "intent", "sentiment"}.issubset(sheet.columns)
    assert "sent_pred" not in sheet.columns
    assert set(sheet["lang"]) == {"en", "hi"}
