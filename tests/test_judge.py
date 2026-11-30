import asyncio
import json

import pytest

from app.judge import (
    Claim,
    ClaimCheck,
    Judgement,
    build_judge_content,
    check_evidence,
    compare,
    drop_citation_markers,
    judge_answer,
    minicheck_claim,
    overall_verdict,
    split_claims,
    strip_citations,
    translate_claim,
)
from app.llm import LLMInvalidOutputError, text_messages
from app.rag import AskResponse, Citation
from tests.conftest import FakeLLM


def claims(*verdicts: str) -> Judgement:
    return Judgement(
        is_decline=False,
        claims=[
            ClaimCheck(
                claim=f"c{i}", about_missing_info=False, source_id="", evidence="", verdict=v
            )
            for i, v in enumerate(verdicts)
        ],
    )


RESPONSE = AskResponse(
    answer="Datamosh richiede premium [aaaaaaaaaaaa]",
    citations=[
        Citation(
            id="aaaaaaaaaaaa", kind="doc", text="- **Access:** Premium\n- **Works on video:** Yes <b>"
        )
    ],
    invalid_citation_ids=[],
    retrieved_ids=["aaaaaaaaaaaa", "bbbbbbbbbbbb"],
    model="fake",
)


@pytest.mark.parametrize(
    ("verdicts", "expected"),
    [
        ((), "faithful"),
        (("supported", "supported"), "faithful"),
        (("supported", "supported", "unsupported"), "partial"),
        (("supported", "unsupported"), "partial"),
        (("unsupported",), "unfaithful"),
        (("supported", "supported", "supported", "contradicted"), "unfaithful"),
    ],
)
def test_overall_verdict(verdicts, expected):
    assert overall_verdict(claims(*verdicts)) == expected


def test_judge_sees_only_cited_sources_escaped():
    content = build_judge_content("Datamosh è gratis?", RESPONSE)
    assert 'id="aaaaaaaaaaaa"' in content
    assert "bbbbbbbbbbbb" not in content
    assert "&lt;b>" in content


def test_judge_sees_month_and_stars_of_reviews():
    response = RESPONSE.model_copy(
        update={
            "citations": [
                *RESPONSE.citations,
                Citation(id="cccccccccccc", kind="review", text="Rotto", month="201903", rating=2),
            ]
        }
    )
    content = build_judge_content("Datamosh funziona?", response)
    assert '<source id="cccccccccccc" kind="review" month="2019-03" stars="2">' in content
    assert '<source id="aaaaaaaaaaaa" kind="doc">' in content


def test_judge_answer_parses_judgement():
    llm = FakeLLM()
    llm.json_answer = json.dumps(
        {
            "is_decline": False,
            "claims": [
                {
                    "claim": "Datamosh richiede premium",
                    "about_missing_info": False,
                    "source_id": "aaaaaaaaaaaa",
                    "evidence": "Access: Premium",
                    "verdict": "supported",
                }
            ],
        }
    )
    judgement = asyncio.run(judge_answer(llm, "Datamosh è gratis?", RESPONSE))
    assert overall_verdict(judgement) == "faithful"


def test_judge_answer_rejects_invalid_output():
    llm = FakeLLM()
    llm.json_answer = '{"is_decline": "maybe"}'
    with pytest.raises(LLMInvalidOutputError):
        asyncio.run(judge_answer(llm, "Datamosh è gratis?", RESPONSE))


def test_compare_counts_problems_and_false_alarms():
    pairs = [
        ("faithful", "faithful"),
        ("faithful", "partial"),
        ("unfaithful", "unfaithful"),
        ("partial", "faithful"),
    ]
    result = compare(pairs)
    assert result["same verdict"] == (2, 4)
    assert result["faithful or not"] == (2, 4)
    assert result["problems found"] == (1, 2)
    assert result["false alarms"] == (1, 2)

def one_claim(evidence: str, source_id: str = "aaaaaaaaaaaa", missing: bool = False) -> Judgement:
    return Judgement(
        is_decline=missing,
        claims=[
            ClaimCheck(
                claim="x",
                about_missing_info=missing,
                source_id=source_id,
                evidence=evidence,
                verdict="supported",
            )
        ],
    )


@pytest.mark.parametrize(
    ("judgement", "expected"),
    [
        (one_claim("access: premium"), "supported"),
        (one_claim("Access:   **Premium**"), "supported"),
        (one_claim("Access: Free"), "unsupported"),
        (one_claim(""), "unsupported"),
        (one_claim("Access: Premium", source_id="bbbbbbbbbbbb"), "unsupported"),
        (one_claim("", source_id="", missing=True), "supported"),
        (one_claim("Access: Premium\nWorks on video: Yes"), "supported"),
        (one_claim("Access: Premium ... Works on video: Yes"), "supported"),
        (one_claim("Access: Premium … Works on video: No"), "unsupported"),
    ],
)
def test_check_evidence(judgement, expected):
    [claim] = check_evidence(judgement, RESPONSE).claims
    assert claim.verdict == expected


def test_drop_citation_markers():
    judgement = Judgement(
        is_decline=False,
        claims=[
            ClaimCheck(
                claim=text, about_missing_info=False, source_id="", evidence="", verdict="supported"
            )
            for text in [
                "[e388a88fdb23, b70bb631683d]",
                "[aaaaaaaaaaaa]",
                "Datamosh è premium [aaaaaaaaaaaa]",
            ]
        ],
    )
    assert [c.claim for c in drop_citation_markers(judgement).claims] == [
        "Datamosh è premium [aaaaaaaaaaaa]"
    ]


@pytest.mark.parametrize(("reply", "expected"), [("Yes", True), (" no.", False)])
def test_minicheck_claim(reply, expected):
    llm = FakeLLM()
    llm.text_answer = reply
    assert asyncio.run(minicheck_claim(llm, "Access: Premium", "Datamosh è premium")) is expected
    assert llm.last_message == "Document: Access: Premium\nClaim: Datamosh è premium"


def test_minicheck_claim_rejects_other_output():
    llm = FakeLLM()
    llm.text_answer = "Maybe"
    with pytest.raises(LLMInvalidOutputError):
        asyncio.run(minicheck_claim(llm, "doc", "claim"))


def test_text_messages_without_system_prompt_keeps_model_default():
    assert text_messages("", "Document: d\nClaim: c") == [
        {"role": "user", "content": "Document: d\nClaim: c"}
    ]
    assert text_messages("Sei un assistente", "ciao")[0] == {
        "role": "system",
        "content": "Sei un assistente",
    }


@pytest.mark.parametrize(
    ("claim", "expected"),
    [
        ("Datamosh è premium [c7c55e09df0b].", "Datamosh è premium."),
        ("Secondo la documentazione [a25614abb351], no.", "Secondo la documentazione, no."),
        ("Lo chiedono [7fed8aba7222, a6513af4edf9]", "Lo chiedono"),
        ("Lo chiedono [7fed8aba7222], [a6513af4edf9]", "Lo chiedono"),
        ("Nessun marcatore qui", "Nessun marcatore qui"),
    ],
)
def test_strip_citations(claim, expected):
    assert strip_citations(claim) == expected


def test_translate_claim_is_literal_and_deterministic():
    llm = FakeLLM()
    llm.text_answer = "  Free users get HIGH.\n"
    assert asyncio.run(translate_claim(llm, "Gratis si ha HIGH.")) == "Free users get HIGH."
    assert llm.last_temperature == 0
    assert "literally" in llm.last_system_prompt


def test_minicheck_claim_without_sources_is_unsupported():
    llm = FakeLLM()
    assert asyncio.run(minicheck_claim(llm, "", "Non si può cambiare la lingua.")) is False
    assert llm.last_temperature is None  # MiniCheck non viene nemmeno chiamato


@pytest.mark.parametrize(
    ("answer", "expected"),
    [
        (
            "Parti da un video HD e salva in MP4. Le opzioni valgono per le foto [e388a88fdb23].",
            [
                Claim("Parti da un video HD e salva in MP4.", False),
                Claim("Le opzioni valgono per le foto.", False),
            ],
        ),
        (
            "Gli utenti segnalano problemi:\n\n- Non parte [aaaaaaaaaaaa].\n- Crasha [bbbbbbbbbbbb].",
            [Claim("Non parte.", False), Claim("Crasha.", False)],
        ),
        (
            "La documentazione non specifica il costo, ma indica che il prezzo è lo stesso.",
            [
                Claim("La documentazione non specifica il costo", True),
                Claim("indica che il prezzo è lo stesso.", False),
            ],
        ),
        (
            "Seleziona Glitch! e disdici. La versione 4.1.13 è nuova.\n\n[01a0f8ac36c8] [aaaaaaaaaaaa]",
            [Claim("Seleziona Glitch! e disdici.", False), Claim("La versione 4.1.13 è nuova.", False)],
        ),
        (
            "Le recensioni non menzionano la password. Non è possibile cambiare lingua.",
            [
                Claim("Le recensioni non menzionano la password.", True),
                Claim("Non è possibile cambiare lingua.", False),
            ],
        ),
    ],
)
def test_split_claims(answer, expected):
    assert split_claims(answer) == expected
