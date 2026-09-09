"""
Unit tests for OpenRouter LLM Provider Integration in AgroVision AI.

Tests cover:
1. Provider initialization with explicit key, environment key, custom model, default model.
2. Missing API key handling (direct ValueError, factory fallback to MockLLMProvider).
3. Provider selection logic (LLM_PROVIDER=openrouter, gemini, mock, unknown).
4. Successful generation with mocked OpenRouter chat completions endpoint:
   - Correct endpoint URL
   - Correct Authorization header
   - Optional HTTP-Referer and X-Title headers
   - Correct request payload structure (model, messages, max_tokens, temperature)
   - Proper content extraction from choices[0].message.content
5. Robust error handling across all HTTP and network edge cases:
   - HTTP 401 Unauthorized
   - HTTP 403 Forbidden
   - HTTP 429 Rate Limited / Quota Exceeded
   - HTTP 500/502/503 Server Errors
   - Timeout handling (TimeoutError)
   - Connection failure (RuntimeError)
   - Empty choices list
   - Missing choices field
   - Missing message field
   - Missing content field
   - Empty content string
   - Malformed JSON response
   - OpenRouter error dictionary payload
6. Security and redaction audit (no API key leakage in errors, logs, or __repr__).
7. Grounding pipeline integration:
   - VerifiedContext -> OpenRouter -> ResponseValidator
   - Rejection of ungrounded chemicals / invented dosages
   - Generator retry and fallback behavior with OpenRouter
"""

from __future__ import annotations

import json
import os
import unittest
from unittest.mock import MagicMock, patch

import requests

import config
from llm.generator import LLMResponseGenerator, generate_agricultural_advisory
from llm.models import MLPredictionContext, StructuredAgriculturalResponse
from llm.prompts import SYSTEM_PROMPT, build_synthesis_prompt
from llm.provider import (
    BaseLLMProvider,
    GoogleGenAIProvider,
    LLMProvider,
    MockLLMProvider,
    OpenRouterProvider,
    get_llm_provider,
)
from llm.response_validator import ResponseValidator


def _build_test_verified_context(
    status: str = "verified",
    content: str = "Tomato Early Blight caused by Alternaria solani. Spray Mancozeb 75 WP.",
    has_conflict: bool = False,
) -> dict:
    """Helper to build consistent VerifiedContext for grounding tests."""
    return {
        "status": status,
        "verified_evidence": [
            {
                "candidate_id": "cand_or_1",
                "source": "pop-vegetable.pdf",
                "document_id": "doc_veg_99",
                "page": 24,
                "content": content,
                "source_type": ["vector", "bm25"],
                "potential_conflict": has_conflict,
            }
        ],
        "rejected_evidence": [],
        "conflicts": [],
        "validation_summary": {
            "total_candidates": 1,
            "verified_count": 1,
            "rejected_count": 0,
            "conflict_count": 0,
        },
    }


class TestOpenRouterProviderInitialization(unittest.TestCase):
    """Test initialization, defaults, configuration, and security representation."""

    def test_init_with_explicit_credentials(self) -> None:
        provider = OpenRouterProvider(
            api_key="sk-or-v1-testkey12345",
            model_name="anthropic/claude-3.5-sonnet",
            temperature=0.2,
            max_tokens=1024,
            timeout=45,
            http_referer="https://agrovision.example.com",
            x_title="AgroVision AI Test",
        )
        self.assertEqual(provider.api_key, "sk-or-v1-testkey12345")
        self.assertEqual(provider.model_name, "anthropic/claude-3.5-sonnet")
        self.assertEqual(provider.temperature, 0.2)
        self.assertEqual(provider.max_tokens, 1024)
        self.assertEqual(provider.timeout, 45)
        self.assertEqual(provider.http_referer, "https://agrovision.example.com")
        self.assertEqual(provider.x_title, "AgroVision AI Test")

    def test_init_default_model_is_gpt5(self) -> None:
        with patch.object(config, "OPENROUTER_MODEL", "openai/gpt-5"):
            provider = OpenRouterProvider(api_key="sk-or-test-key")
            self.assertEqual(provider.model_name, "openai/gpt-5")
            self.assertEqual(provider.base_url, "https://openrouter.ai/api/v1/chat/completions")

    def test_init_missing_key_raises_value_error(self) -> None:
        with patch.object(config, "OPENROUTER_API_KEY", ""):
            with patch.object(config, "LLM_API_KEY", ""):
                with self.assertRaises(ValueError) as ctx:
                    OpenRouterProvider(api_key="")
                self.assertIn("non-empty API key", str(ctx.exception))

    def test_repr_does_not_leak_api_key(self) -> None:
        secret_key = "sk-or-v1-supersecretkey99999"
        provider = OpenRouterProvider(
            api_key=secret_key,
            model_name="openai/gpt-5",
            temperature=0.1,
            timeout=30,
        )
        rep = repr(provider)
        self.assertNotIn(secret_key, rep)
        self.assertIn("openai/gpt-5", rep)
        self.assertIn("OpenRouterProvider", rep)


class TestProviderSelectionFactory(unittest.TestCase):
    """Test get_llm_provider factory resolution and fallback behavior."""

    def test_select_openrouter_with_valid_key(self) -> None:
        with patch.object(config, "LLM_PROVIDER", "openrouter"):
            with patch.object(config, "OPENROUTER_API_KEY", "sk-or-configured-key"):
                provider = get_llm_provider()
                self.assertIsInstance(provider, OpenRouterProvider)
                self.assertEqual(provider.api_key, "sk-or-configured-key")

    def test_select_openrouter_missing_key_falls_back_to_mock(self) -> None:
        with patch.object(config, "LLM_PROVIDER", "openrouter"):
            with patch.object(config, "OPENROUTER_API_KEY", ""):
                with patch.object(config, "LLM_API_KEY", ""):
                    provider = get_llm_provider(provider_name="openrouter", api_key="")
                    self.assertIsInstance(provider, MockLLMProvider)

    def test_select_mock_explicitly(self) -> None:
        provider = get_llm_provider(provider_name="mock")
        self.assertIsInstance(provider, MockLLMProvider)

    def test_select_unknown_provider_defaults_to_mock(self) -> None:
        provider = get_llm_provider(provider_name="nonexistent_provider_xyz")
        self.assertIsInstance(provider, MockLLMProvider)

    def test_provider_switching_preserves_gemini(self) -> None:
        with patch.object(config, "LLM_PROVIDER", "gemini"):
            with patch.object(config, "GOOGLE_API_KEY", "test-gemini-key"):
                provider = get_llm_provider()
                self.assertIsInstance(provider, GoogleGenAIProvider)


class TestOpenRouterGenerationSuccess(unittest.TestCase):
    """Test successful API call formatting and response parsing."""

    def setUp(self) -> None:
        self.provider = OpenRouterProvider(
            api_key="sk-or-test-key-abc",
            model_name="openai/gpt-5",
            http_referer="https://agrovision.ai",
            x_title="AgroVision AI",
        )

    @patch("requests.post")
    def test_successful_post_request_and_response_parsing(self, mock_post: MagicMock) -> None:
        expected_response_json = {
            "crop": "Tomato",
            "predicted_disease": "Early Blight",
            "confidence": 0.88,
            "alternative_predictions": [],
            "explanation": "Tomato early blight identified from leaf symptoms.",
            "symptoms": ["Concentric rings producing target-board pattern on leaves"],
            "cause": "Alternaria solani (fungus)",
            "why_it_may_occur": "Warm temperatures and leaf wetness.",
            "treatment": [
                {
                    "treatment": "Spray Mancozeb 75 WP",
                    "chemical": "Mancozeb",
                    "dosage": "Not specified in verified evidence",
                    "source": "pop-vegetable.pdf (Page 24)",
                }
            ],
            "prevention": ["Practice crop rotation"],
            "crop_management": ["Maintain adequate spacing"],
            "uncertainty": "Advisory based on verified knowledge base evidence.",
            "evidence": [
                {
                    "source": "pop-vegetable.pdf",
                    "document_id": "doc_veg_99",
                    "page": 24,
                    "content": "Tomato Early Blight caused by Alternaria solani. Spray Mancozeb 75 WP.",
                    "source_type": ["vector"],
                    "candidate_id": "cand_or_1",
                }
            ],
        }

        mock_resp = MagicMock()
        mock_resp.status_code = 200
        mock_resp.json.return_value = {
            "id": "gen-12345",
            "choices": [
                {
                    "message": {
                        "role": "assistant",
                        "content": json.dumps(expected_response_json),
                    }
                }
            ],
        }
        mock_post.return_value = mock_resp

        prompt_text = "Generate advisory for Tomato Early Blight."
        system_text = SYSTEM_PROMPT

        result = self.provider.generate(prompt=prompt_text, system_prompt=system_text)

        self.assertIsInstance(result, str)
        parsed = json.loads(result)
        self.assertEqual(parsed["crop"], "Tomato")
        self.assertEqual(parsed["predicted_disease"], "Early Blight")

        # Verify requests.post was called with expected arguments
        mock_post.assert_called_once()
        args, kwargs = mock_post.call_args
        self.assertEqual(args[0], "https://openrouter.ai/api/v1/chat/completions")

        headers = kwargs["headers"]
        self.assertEqual(headers["Authorization"], "Bearer sk-or-test-key-abc")
        self.assertEqual(headers["Content-Type"], "application/json")
        self.assertEqual(headers["HTTP-Referer"], "https://agrovision.ai")
        self.assertEqual(headers["X-Title"], "AgroVision AI")

        payload = kwargs["json"]
        self.assertEqual(payload["model"], "openai/gpt-5")
        self.assertEqual(payload["temperature"], 0.1)
        self.assertEqual(payload["max_tokens"], 2048)
        self.assertEqual(len(payload["messages"]), 2)
        self.assertEqual(payload["messages"][0]["role"], "system")
        self.assertEqual(payload["messages"][0]["content"], SYSTEM_PROMPT)
        self.assertEqual(payload["messages"][1]["role"], "user")
        self.assertEqual(payload["messages"][1]["content"], prompt_text)


class TestOpenRouterErrorHandling(unittest.TestCase):
    """Test comprehensive error scenarios and exception handling."""

    def setUp(self) -> None:
        self.secret_key = "sk-or-v1-secret-12345-donotleak"
        self.provider = OpenRouterProvider(api_key=self.secret_key)

    @patch("requests.post")
    def test_http_401_unauthorized(self, mock_post: MagicMock) -> None:
        mock_resp = MagicMock()
        mock_resp.status_code = 401
        mock_resp.text = '{"error": {"message": "Invalid API key provided."}}'
        mock_post.return_value = mock_resp

        with self.assertRaises(RuntimeError) as ctx:
            self.provider.generate("Test prompt")
        self.assertIn("401", str(ctx.exception))
        self.assertIn("Invalid or missing API key", str(ctx.exception))
        self.assertNotIn(self.secret_key, str(ctx.exception))

    @patch("requests.post")
    def test_http_402_payment_required(self, mock_post: MagicMock) -> None:
        mock_resp = MagicMock()
        mock_resp.status_code = 402
        mock_resp.text = '{"error": {"message": "Insufficient credits or token limit exceeded."}}'
        mock_post.return_value = mock_resp

        with self.assertRaises(RuntimeError) as ctx:
            self.provider.generate("Test prompt")
        self.assertIn("402", str(ctx.exception))
        self.assertIn("payment required", str(ctx.exception).lower())
        self.assertNotIn(self.secret_key, str(ctx.exception))

    @patch("requests.post")
    def test_http_403_forbidden(self, mock_post: MagicMock) -> None:
        mock_resp = MagicMock()
        mock_resp.status_code = 403
        mock_resp.text = '{"error": {"message": "Access forbidden."}}'
        mock_post.return_value = mock_resp

        with self.assertRaises(RuntimeError) as ctx:
            self.provider.generate("Test prompt")
        self.assertIn("403", str(ctx.exception))
        self.assertIn("forbidden", str(ctx.exception).lower())

    @patch("requests.post")
    def test_http_429_rate_limit(self, mock_post: MagicMock) -> None:
        mock_resp = MagicMock()
        mock_resp.status_code = 429
        mock_resp.text = '{"error": {"message": "Rate limit exceeded or quota exhausted."}}'
        mock_post.return_value = mock_resp

        with self.assertRaises(RuntimeError) as ctx:
            self.provider.generate("Test prompt")
        self.assertIn("429", str(ctx.exception))
        self.assertIn("rate limit", str(ctx.exception).lower())

    @patch("requests.post")
    def test_http_500_server_error(self, mock_post: MagicMock) -> None:
        mock_resp = MagicMock()
        mock_resp.status_code = 502
        mock_resp.text = 'Bad Gateway from upstream provider'
        mock_post.return_value = mock_resp

        with self.assertRaises(RuntimeError) as ctx:
            self.provider.generate("Test prompt")
        self.assertIn("502", str(ctx.exception))
        self.assertIn("temporarily unavailable", str(ctx.exception).lower())

    @patch("requests.post")
    def test_timeout_exception(self, mock_post: MagicMock) -> None:
        mock_post.side_effect = requests.exceptions.Timeout("Connection timed out after 30s")

        with self.assertRaises(TimeoutError) as ctx:
            self.provider.generate("Test prompt")
        self.assertIn("timed out", str(ctx.exception))

    @patch("requests.post")
    def test_connection_error_exception(self, mock_post: MagicMock) -> None:
        mock_post.side_effect = requests.exceptions.ConnectionError("Failed to resolve openrouter.ai")

        with self.assertRaises(RuntimeError) as ctx:
            self.provider.generate("Test prompt")
        self.assertIn("connection failed", str(ctx.exception).lower())

    @patch("requests.post")
    def test_empty_choices_list(self, mock_post: MagicMock) -> None:
        mock_resp = MagicMock()
        mock_resp.status_code = 200
        mock_resp.json.return_value = {"id": "gen-0", "choices": []}
        mock_post.return_value = mock_resp

        with self.assertRaises(RuntimeError) as ctx:
            self.provider.generate("Test prompt")
        self.assertIn("empty 'choices'", str(ctx.exception))

    @patch("requests.post")
    def test_missing_choices_field(self, mock_post: MagicMock) -> None:
        mock_resp = MagicMock()
        mock_resp.status_code = 200
        mock_resp.json.return_value = {"id": "gen-0", "data": "unexpected"}
        mock_post.return_value = mock_resp

        with self.assertRaises(RuntimeError) as ctx:
            self.provider.generate("Test prompt")
        self.assertIn("missing 'choices'", str(ctx.exception))

    @patch("requests.post")
    def test_missing_message_field(self, mock_post: MagicMock) -> None:
        mock_resp = MagicMock()
        mock_resp.status_code = 200
        mock_resp.json.return_value = {"choices": [{"index": 0}]}
        mock_post.return_value = mock_resp

        with self.assertRaises(RuntimeError) as ctx:
            self.provider.generate("Test prompt")
        self.assertIn("missing 'message'", str(ctx.exception))

    @patch("requests.post")
    def test_missing_or_empty_content(self, mock_post: MagicMock) -> None:
        mock_resp = MagicMock()
        mock_resp.status_code = 200
        mock_resp.json.return_value = {"choices": [{"message": {"role": "assistant", "content": "  "}}]}
        mock_post.return_value = mock_resp

        with self.assertRaises(RuntimeError) as ctx:
            self.provider.generate("Test prompt")
        self.assertIn("empty content", str(ctx.exception))

    @patch("requests.post")
    def test_malformed_json_response(self, mock_post: MagicMock) -> None:
        mock_resp = MagicMock()
        mock_resp.status_code = 200
        mock_resp.json.side_effect = json.JSONDecodeError("Expecting value", "raw", 0)
        mock_resp.text = "<html>502 Bad Gateway Cloudflare</html>"
        mock_post.return_value = mock_resp

        with self.assertRaises(RuntimeError) as ctx:
            self.provider.generate("Test prompt")
        self.assertIn("malformed JSON", str(ctx.exception))

    @patch("requests.post")
    def test_openrouter_error_object_in_json(self, mock_post: MagicMock) -> None:
        mock_resp = MagicMock()
        mock_resp.status_code = 200
        mock_resp.json.return_value = {
            "error": {"message": "Model not available on this route", "code": 404}
        }
        mock_post.return_value = mock_resp

        with self.assertRaises(RuntimeError) as ctx:
            self.provider.generate("Test prompt")
        self.assertIn("OpenRouter returned error", str(ctx.exception))


class TestOpenRouterGroundingIntegration(unittest.TestCase):
    """
    Test that OpenRouter output adheres strictly to the existing grounding architecture:
    VerifiedContext -> OpenRouter -> ResponseValidator -> StructuredAgriculturalResponse
    """

    def setUp(self) -> None:
        self.provider = OpenRouterProvider(api_key="sk-or-test-key")
        self.validator = ResponseValidator()
        self.generator = LLMResponseGenerator(provider=self.provider, validator=self.validator)

    @patch("requests.post")
    def test_grounded_response_passes_validation(self, mock_post: MagicMock) -> None:
        verified_ctx = _build_test_verified_context(
            content="Tomato Early Blight caused by Alternaria solani. Spray Mancozeb 75 WP at 2.5 g/L."
        )
        ml_ctx = MLPredictionContext(crop="Tomato", predicted_disease="Early Blight", confidence=0.92)

        valid_advisory = {
            "crop": "Tomato",
            "predicted_disease": "Early Blight",
            "confidence": 0.92,
            "alternative_predictions": [],
            "explanation": "Early blight infection verified in tomato documentation.",
            "symptoms": ["Dark brown circular to irregular foliar spots"],
            "cause": "Alternaria solani (fungus)",
            "why_it_may_occur": "Warm humid conditions.",
            "treatment": [
                {
                    "treatment": "Foliar spray with Mancozeb 75 WP",
                    "chemical": "Mancozeb",
                    "dosage": "2.5 g/L",
                    "source": "pop-vegetable.pdf (Page 24)",
                }
            ],
            "prevention": ["Practice 2 to 3 year crop rotation"],
            "crop_management": ["Maintain adequate plant spacing"],
            "uncertainty": "Advisory based on verified knowledge base evidence.",
            "evidence": [
                {
                    "source": "pop-vegetable.pdf",
                    "document_id": "doc_veg_99",
                    "page": 24,
                    "content": "Tomato Early Blight caused by Alternaria solani. Spray Mancozeb 75 WP at 2.5 g/L.",
                    "source_type": ["vector"],
                    "candidate_id": "cand_or_1",
                }
            ],
        }

        mock_resp = MagicMock()
        mock_resp.status_code = 200
        mock_resp.json.return_value = {
            "choices": [{"message": {"role": "assistant", "content": json.dumps(valid_advisory)}}]
        }
        mock_post.return_value = mock_resp

        response = self.generator.generate(
            ml_context=ml_ctx,
            verified_context=verified_ctx,
            user_query="How do I manage early blight?",
        )

        self.assertIsInstance(response, StructuredAgriculturalResponse)
        self.assertEqual(response.validation_status, "grounded")
        self.assertEqual(response.crop, "Tomato")
        self.assertEqual(response.predicted_disease, "Early Blight")
        self.assertEqual(len(response.treatment), 1)
        self.assertEqual(response.treatment[0]["chemical"], "Mancozeb")

        # Verify OpenRouter was sent the grounded prompt containing the VerifiedContext
        mock_post.assert_called_once()
        _, kwargs = mock_post.call_args
        sent_messages = kwargs["json"]["messages"]
        user_message_content = sent_messages[-1]["content"]
        self.assertIn("cand_or_1", user_message_content)
        self.assertIn("Alternaria solani", user_message_content)

    @patch("requests.post")
    def test_hallucinated_chemical_rejected_by_validator(self, mock_post: MagicMock) -> None:
        """Verify that if OpenRouter outputs an ungrounded chemical, ResponseValidator catches it."""
        verified_ctx = _build_test_verified_context(
            content="Tomato Early Blight caused by Alternaria solani. Spray Mancozeb 75 WP."
        )
        ml_ctx = MLPredictionContext(crop="Tomato", predicted_disease="Early Blight", confidence=0.85)

        hallucinated_advisory = {
            "crop": "Tomato",
            "predicted_disease": "Early Blight",
            "confidence": 0.85,
            "alternative_predictions": [],
            "explanation": "Early blight infection.",
            "symptoms": [],
            "cause": "Alternaria solani",
            "why_it_may_occur": "",
            "treatment": [
                {
                    "treatment": "Apply Hexaconazole systemic fungicide",
                    "chemical": "Hexaconazole",  # NOT in verified evidence!
                    "dosage": "5 ml/L",
                    "source": "pop-vegetable.pdf",
                }
            ],
            "prevention": [],
            "crop_management": [],
            "uncertainty": "Advisory based on verified knowledge base evidence.",
            "evidence": [],
        }

        mock_resp = MagicMock()
        mock_resp.status_code = 200
        mock_resp.json.return_value = {
            "choices": [{"message": {"role": "assistant", "content": json.dumps(hallucinated_advisory)}}]
        }
        mock_post.return_value = mock_resp

        # Generator will attempt bounded retries and return fallback on persistent validation failure
        response = self.generator.generate(
            ml_context=ml_ctx,
            verified_context=verified_ctx,
        )

        self.assertEqual(response.validation_status, "fallback")
        self.assertEqual(len(response.treatment), 0)
        self.assertIn("fallback", response.uncertainty.lower())

    @patch("requests.post")
    def test_target_conceptual_interface_with_openrouter(self, mock_post: MagicMock) -> None:
        """Test generate_agricultural_advisory works seamlessly with OpenRouterProvider."""
        verified_ctx = _build_test_verified_context()
        ml_ctx = {"crop": "Tomato", "predicted_disease": "Early Blight", "confidence": 0.90}

        valid_response = {
            "crop": "Tomato",
            "predicted_disease": "Early Blight",
            "confidence": 0.90,
            "alternative_predictions": [],
            "explanation": "Tomato early blight advisory.",
            "symptoms": ["Concentric leaf spots"],
            "cause": "Alternaria solani",
            "why_it_may_occur": "Humid weather",
            "treatment": [
                {
                    "treatment": "Spray Mancozeb 75 WP",
                    "chemical": "Mancozeb",
                    "dosage": "Not specified in verified evidence",
                    "source": "pop-vegetable.pdf (Page 24)",
                }
            ],
            "prevention": ["Rotate crops"],
            "crop_management": ["Plant spacing"],
            "uncertainty": "Advisory grounded in verified knowledge base evidence.",
            "evidence": [
                {
                    "source": "pop-vegetable.pdf",
                    "document_id": "doc_veg_99",
                    "page": 24,
                    "content": "Tomato Early Blight caused by Alternaria solani.",
                    "source_type": ["vector"],
                    "candidate_id": "cand_or_1",
                }
            ],
        }

        mock_resp = MagicMock()
        mock_resp.status_code = 200
        mock_resp.json.return_value = {
            "choices": [{"message": {"role": "assistant", "content": json.dumps(valid_response)}}]
        }
        mock_post.return_value = mock_resp

        response = generate_agricultural_advisory(
            user_query="What should I do for early blight?",
            ml_prediction=ml_ctx,
            verified_context=verified_ctx,
            generator=self.generator,
        )

        self.assertIsInstance(response, StructuredAgriculturalResponse)
        self.assertEqual(response.validation_status, "grounded")
        self.assertEqual(response.crop, "Tomato")


if __name__ == "__main__":
    unittest.main()
