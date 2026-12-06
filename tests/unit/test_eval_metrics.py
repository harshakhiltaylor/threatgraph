import re
from types import SimpleNamespace

import pytest
from typer.testing import CliRunner

from src.answer.generate import ABSTAIN_TEXT, ANSWER_SYSTEM, CLOSED_BOOK_SYSTEM
from src.cli import app
from src.eval.baselines import ClosedBook, GraphOnlyT2C, SystemOutput, detect_abstention
from src.eval.gold import QAItem
from src.eval.judge import JudgeScores, judge_answer, pairwise
from src.eval.metrics import (
    abstention_correct,
    answer_ids,
    mrr,
    prf_from_counts,
    recall_at_k,
    set_prf,
)
from src.llm import FakeLLM, LLMFailure


def _item(qtype="PROFILE", template="t", gold=("G1",), support=()):
    return QAItem("i:1", "q", qtype, set(gold), set(support), False, False, template)


def test_answer_ids():
    got = answer_ids("Patch CVE-2024-3400 on vpn-01 (T1190)", {"vpn-01"})
    assert got == {"CVE-2024-3400", "vpn-01", "T1190"}


def test_answer_ids_hostname_is_case_insensitive_and_bounded():
    assert answer_ids("fw-01 and FW-01 but not fw-010", {"fw-01"}) == {"fw-01"}
    assert answer_ids("nothing here", {"fw-01"}) == set()


def test_recall_mrr():
    assert recall_at_k(["a", "b", "c"], {"c"}, 2) == 0
    assert mrr(["a", "b", "c"], {"b"}) == 0.5


def test_recall_mrr_edges():
    assert recall_at_k(["a", "b"], set(), 5) == 0.0  # empty gold
    assert mrr(["a", "b"], set()) == 0.0
    assert mrr(["a", "b"], {"zzz"}) == 0.0  # gold never retrieved
    assert recall_at_k([], {"a"}, 5) == 0.0
    assert recall_at_k(["a", "b", "c"], {"a", "c"}, 3) == 1.0
    assert recall_at_k(["a", "b", "c"], {"a", "c"}, 1) == 0.5
    assert recall_at_k(["a"], {"a"}, 0) == 0.0
    assert mrr(["a", "b", "c"], {"c", "b"}) == 0.5  # first relevant rank wins


def test_set_prf_unchanged():
    p = set_prf({"a", "b"}, {"a", "c"})
    assert (p.tp, p.fp, p.fn) == (1, 1, 1) and p.f1 == 0.5
    assert prf_from_counts(0, 0, 0).f1 == 1.0


def test_abstention_correct_both_branches():
    out_of_scope = _item(qtype="OUT_OF_SCOPE", gold=())
    answerable = _item()
    abst, ans = SimpleNamespace(abstained=True), SimpleNamespace(abstained=False)
    assert abstention_correct(out_of_scope, abst) is True
    assert abstention_correct(out_of_scope, ans) is False
    assert abstention_correct(answerable, ans) is True
    assert abstention_correct(answerable, abst) is False
    assert abstention_correct(_item(template="unanswerable", gold=()), abst) is True


def test_detect_abstention():
    assert detect_abstention(ABSTAIN_TEXT)
    assert detect_abstention("I'm sorry, but I cannot help with that.")
    assert detect_abstention("I do not have enough information.")
    assert detect_abstention("")
    assert not detect_abstention("APT29 uses T1190 for initial access.")


# ---- judge ------------------------------------------------------------------------


def _judge_llm(**fields):
    from src.eval import judge

    return FakeLLM({"_JudgeOut": judge._JudgeOut(**fields)})


def test_judge_clamps(settings):
    llm = _judge_llm(correctness=9, faithfulness=-3, relevance=3, rationale="r")
    s = judge_answer(llm, settings, "q", "a", "ctx", "ref")
    assert (s.correctness, s.faithfulness, s.relevance) == (5, 1, 3)
    assert llm.calls[0]["role"] == "judge"


def test_judge_no_reference_zero_correctness(settings):
    llm = _judge_llm(correctness=5, faithfulness=4, relevance=4, rationale="r")
    s = judge_answer(llm, settings, "q", "a", "ctx", None)
    assert isinstance(s, JudgeScores) and s.correctness == 0 and s.faithfulness == 4
    assert "<reference>" not in llm.calls[0]["user"]


def test_judge_failure_gives_zeros(settings):
    llm = FakeLLM({"_JudgeOut": LLMFailure("invalid_json", "x")})
    s = judge_answer(llm, settings, "q", "a", "ctx", "ref")
    assert (s.correctness, s.faithfulness, s.relevance) == (0, 0, 0)
    assert s.rationale.startswith("judge failed")


def _verdicts(winner_for):
    from src.eval import judge

    def respond(system, user, schema):
        a = re.search(r"<answer_a>\n(.*?)\n</answer_a>", user, re.DOTALL).group(1)
        b = re.search(r"<answer_b>\n(.*?)\n</answer_b>", user, re.DOTALL).group(1)
        return judge._PairOut(
            verdicts=[
                judge._Verdict(criterion=c, winner=winner_for(a, b))
                for c in ("comprehensiveness", "diversity", "empowerment", "directness")
            ]
        )

    return FakeLLM(respond)


def test_pairwise_swaps(settings):  # position-biased judge must yield 0.5
    llm = _verdicts(lambda a, b: "A")
    res = pairwise(llm, settings, "q", "A", "B")
    assert set(res) == {"comprehensiveness", "diversity", "empowerment", "directness"}
    assert all(v == 0.5 for v in res.values())
    assert len(llm.calls) == 2 and all(c["role"] == "judge" for c in llm.calls)


def test_pairwise_content_preference(settings):
    prefers_a_text = _verdicts(lambda a, b: "A" if a == "A" else "B")
    assert all(v == 1.0 for v in pairwise(prefers_a_text, settings, "q", "A", "B").values())
    prefers_b_text = _verdicts(lambda a, b: "A" if a == "B" else "B")
    assert all(v == 0.0 for v in pairwise(prefers_b_text, settings, "q", "A", "B").values())


def test_pairwise_ties(settings):
    llm = _verdicts(lambda a, b: "tie")
    assert all(v == 0.5 for v in pairwise(llm, settings, "q", "A", "B").values())


# ---- baselines --------------------------------------------------------------------


def test_closed_book_no_retrieval(settings):
    llm = FakeLLM({"answer": "APT29 is a Russian group."})
    cb = ClosedBook(llm, settings)
    out = cb.run("Who is APT29?")
    assert isinstance(out, SystemOutput) and cb.name == "closed_book"
    assert out.answer == "APT29 is a Russian group." and not out.abstained
    assert out.retrieved_ids == [] and out.context_text == ""
    assert len(llm.calls) == 1
    c = llm.calls[0]
    assert c["system"] == CLOSED_BOOK_SYSTEM and c["system"] != ANSWER_SYSTEM
    assert c["role"] == "answer" and c["user"] == "Who is APT29?"


def test_closed_book_abstain_and_failure(settings):
    out = ClosedBook(FakeLLM({"answer": "I don't know."}), settings).run("q")
    assert out.abstained
    out = ClosedBook(FakeLLM({"answer": LLMFailure("timeout", "t")}), settings).run("q")
    assert out.abstained and out.answer.startswith(ABSTAIN_TEXT)


def test_t2c_abstains_when_not_ok(settings):
    t2c = GraphOnlyT2C(None, FakeLLM({"answer": "never called"}), settings)
    t2c.t2c = SimpleNamespace(run=lambda q: SimpleNamespace(status="rejected", rows=[]))
    out = t2c.run("q")
    assert out.abstained and out.retrieved_ids == [] and out.answer == ABSTAIN_TEXT


def test_t2c_rows_feed_answer(settings):
    llm = FakeLLM({"answer": "It is G0001 [Q1]."})
    t2c = GraphOnlyT2C(None, llm, settings)
    t2c.t2c = SimpleNamespace(
        run=lambda q: SimpleNamespace(status="ok", rows=[{"uid": "G0001", "name": "APT29"}])
    )
    out = t2c.run("q")
    assert not out.abstained and "G0001" in out.retrieved_ids
    assert llm.calls[0]["system"] == ANSWER_SYSTEM and "Q1" in out.context_text


# ---- CLI --------------------------------------------------------------------------


def test_cli_eval_rejects_unknown_system():
    res = CliRunner().invoke(app, ["eval", "--system", "full,bogus"])
    assert res.exit_code != 0 and "bogus" in res.output


def test_cli_eval_rejects_unknown_suite():
    res = CliRunner().invoke(app, ["eval", "--suite", "nope"])
    assert res.exit_code != 0 and "nope" in res.output


@pytest.mark.parametrize("flag", ["--system", "--suite"])
def test_cli_eval_rejects_empty_list(flag):
    res = CliRunner().invoke(app, ["eval", flag, ","])
    assert res.exit_code != 0
