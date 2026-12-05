from app import writing


def test_asks_for_each_kind():
    assert writing.kind_of("Write a letter to my manager for 2 days leave") == "letter"
    assert writing.kind_of("write an email to my teacher about the exam") == "email"
    assert writing.kind_of("Make a report on solar energy") == "report"
    assert writing.kind_of("write an essay on discipline") == "essay"


def test_hinglish_requests():
    assert writing.kind_of("principal ko leave application likh do") == "letter"
    assert writing.kind_of("solar energy par report banao") == "report"
    assert writing.kind_of("mujhe discipline par essay chahiye") == "essay"


def test_first_kind_named_wins():
    assert writing.kind_of("Write a report on postal letters") == "report"


def test_questions_and_normal_chat_are_not_writing():
    for text in ["What is a report?", "how to write an essay", "Hi, how are you?", "What is the capital of France?",
                 "my report card came today", "explain what a letter of credit is"]:
        assert writing.kind_of(text) is None, text


def test_follow_up_keeps_the_kind():
    assert writing.kind_for_chat(["Write a report on solar energy", "make it shorter"]) == "report"
    assert writing.kind_for_chat(["Write a report on solar energy", "What is the capital of France?"]) is None
    assert writing.kind_for_chat(["hello", "make it shorter"]) is None
    assert writing.kind_for_chat([]) is None


def test_every_kind_has_rules_and_the_budget_is_larger_than_a_chat_answer():
    for kind in ("letter", "email", "report", "essay"):
        rules = writing.rules_for(kind)
        assert "Plain text only" in rules and len(rules) > 300
    assert writing.MAX_TOKENS >= 3000
