from types import SimpleNamespace

from app.api import routes
from app.core.prompts import KNOWLEDGE_BASE_DISCLAIMER_AR
from app.schemas.chat import ChatRequest
from app.services.groq_service import GroqService, Route
import pytest
from fastapi import HTTPException
import httpx
from openai import OpenAI
from app.services.retrieval import RetrievalService


class FakeConversations:
    def __init__(self):
        self.saved = []

    def create_or_get(self, conversation_id=None):
        return conversation_id or "conversation-1"

    def prepare_context(self, conversation_id, groq):
        return "", []

    def save_message(self, conversation_id, role, content, sources=None):
        self.saved.append((role, content))


class FakeGroq:
    def __init__(self, intent="general", answer="إجابة عربية مفيدة"):
        self.intent = intent
        self.answer = answer
        self.rewrite_called = False
        self.classify_called = False

    def classify_intent(self, summary, recent, message):
        return Route(intent=self.intent)

    def answer_without_evidence(self, question, summary, recent):
        return self.answer

    def rewrite_query(self, summary, recent, message):
        self.rewrite_called = True
        return message


def test_general_question_does_not_add_legal_disclaimer_or_retrieve(monkeypatch):
    conversations = FakeConversations()
    groq = FakeGroq()
    monkeypatch.setattr(routes, "ConversationStore", lambda: conversations)
    monkeypatch.setattr(routes, "GroqService", lambda: groq)

    response = routes.chat(ChatRequest(message="Explain Python"))

    assert response.answer == "إجابة عربية مفيدة"
    assert response.sources == []
    assert groq.rewrite_called is False
    assert KNOWLEDGE_BASE_DISCLAIMER_AR not in response.answer


def test_empty_legal_index_returns_answer_instead_of_503(monkeypatch):
    conversations = FakeConversations()
    groq = FakeGroq(intent="legal")
    monkeypatch.setattr(routes, "ConversationStore", lambda: conversations)
    monkeypatch.setattr(routes, "GroqService", lambda: groq)
    monkeypatch.setattr(routes, "get_settings", lambda: SimpleNamespace(max_cosine_distance=0.4,model_context_window=8192,max_context_tokens=6000))
    monkeypatch.setattr(
        "app.services.vector_store.get_vector_store",
        lambda: SimpleNamespace(collection=SimpleNamespace(count=lambda: 0)),
    )

    response = routes.chat(ChatRequest(message="ما هي حقوقي في الفصل التعسفي؟"))

    assert response.status == "answered"
    assert response.answer.startswith("إجابة عربية مفيدة")
    assert KNOWLEDGE_BASE_DISCLAIMER_AR in response.answer
    assert groq.rewrite_called is False


def test_partial_legal_answer_is_kept_and_invalid_citations_are_removed(monkeypatch):
    conversations = FakeConversations()
    groq = FakeGroq(intent="legal")
    groq.assess_and_answer = lambda **kwargs: {
        "sufficient": False,
        "needs_clarification": False,
        "answer": "الجزء المدعوم [S1، S99] والمرجع غير الموجود [S99].",
        "source_ids": ["S1", "S99"],
    }

    class FakeRetrieval:
        strategy_used = "vector"

        def classify_evidence(self, sources):
            return {"strategy": "vector"}
        def search(self, query):
            return [{"distance": 0.1, "text":"دليل"}]

        def build_context(self, chunks, fits):
            return "دليل قانوني", [{
                "source_id": "S1",
                "chunk_id": "chunk-test",
                "law_name": "قانون تجريبي",
                "categories": "",
                "unit_label": "",
                "unit_type": "",
                "article_number": "",
                "excerpt": "نص الدليل",
            }]

    monkeypatch.setattr(routes, "ConversationStore", lambda: conversations)
    monkeypatch.setattr(routes, "GroqService", lambda: groq)
    monkeypatch.setattr(routes, "RetrievalService", FakeRetrieval)
    monkeypatch.setattr(routes, "get_settings", lambda: SimpleNamespace(max_cosine_distance=0.4,model_context_window=8192,max_context_tokens=6000))
    monkeypatch.setattr(
        "app.services.vector_store.get_vector_store",
        lambda: SimpleNamespace(collection=SimpleNamespace(count=lambda: 1)),
    )

    response = routes.chat(ChatRequest(message="اشرح حقوق العامل"))

    assert "الجزء المدعوم [S1]" in response.answer
    assert "[S99]" not in response.answer
    assert [source.source_id for source in response.sources] == ["S1"]


def test_malformed_classifier_response_does_not_default_everything_to_legal():
    groq = GroqService.__new__(GroqService)
    groq._completion = lambda *args, **kwargs: "not json"

    with pytest.raises(RuntimeError, match="invalid routing"):
        groq.classify_intent("", [], "Explain Python")


def test_lease_routing_and_unknown_long_question():
    assert routes._fast_intent("متى يجوز طلب إخلاء العين المؤجرة؟") == "legal"
    assert routes._fast_intent("متى تجب نفقة الزوجة وما الذي تشمل؟") is None


def test_invalid_answer_does_not_generate_twice():
    service = GroqService.__new__(GroqService)
    calls = []
    def malformed(*args, **kwargs):
        calls.append(1)
        return '{"answer": []}'
    service._completion = malformed
    with pytest.raises(RuntimeError, match="invalid grounded"):
        service.assess_and_answer("سؤال", "", [], "دليل")
    assert len(calls) == 1

def test_unavailable_ollama_returns_503_once(monkeypatch):
    calls = []
    def unavailable(request):
        calls.append(request.url)
        raise httpx.ConnectError("offline", request=request)
    service = GroqService.__new__(GroqService)
    service.local_gemma4 = True
    service.model = "gemma"
    service.client = OpenAI(api_key="local", base_url="http://localhost/v1", max_retries=0,
                            http_client=httpx.Client(transport=httpx.MockTransport(unavailable)))
    monkeypatch.setattr(routes, "GroqService", lambda: service)
    monkeypatch.setattr(routes, "ConversationStore", FakeConversations)
    with pytest.raises(HTTPException) as failure:
        routes.chat(ChatRequest(message="وإيه المدة؟"))
    assert failure.value.status_code == 503
    assert len(calls) == 1


def test_followup_search_uses_prior_topic(monkeypatch):
    conversations = FakeConversations()
    history = [{"role": "user", "content": "إخلاء العين المؤجرة"}]
    conversations.prepare_context = lambda *_: ("", history)
    service = FakeGroq()
    service.classify_intent = lambda *_: Route(intent="legal", query="مدة الإخلاء")
    searches = []
    def search(query):
        searches.append(query)
        return []
    monkeypatch.setattr(routes, "GroqService", lambda: service)
    monkeypatch.setattr(routes, "ConversationStore", lambda: conversations)
    monkeypatch.setattr(routes, "RetrievalService", lambda: SimpleNamespace(search=search, strategy_used="vector"))
    monkeypatch.setattr("app.services.vector_store.get_vector_store",
                        lambda: SimpleNamespace(collection=SimpleNamespace(count=lambda: 1)))
    response = routes.chat(ChatRequest(message="وإيه المدة؟"))
    assert searches == [response.retrieval_query]
    assert "الإخلاء" in searches[0]


def test_context_deduplicates_and_drops_old_history(monkeypatch):
    monkeypatch.setattr(routes, "_token_counter", lambda: len)
    settings = SimpleNamespace(max_context_tokens=500, model_context_window=3500)
    chunk = {"id":"a", "text":"دليل الاختبار", "metadata":{}}
    context, sources, summary, recent = routes._prepare_evidence(
        RetrievalService.__new__(RetrievalService), [chunk, dict(chunk, id="b")],
        "سؤال", "x" * 3500, [], settings)
    assert summary == ""
    assert len(sources) == 1
    assert sources[0]["excerpt"] in context
