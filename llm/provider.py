"""
LLM Provider Abstraction and Implementations for AgroVision AI.

Provides LLMProvider / BaseLLMProvider interface, GoogleGenAIProvider for live Gemini inference,
and deterministic closed-world MockLLMProvider for offline testing, CI, and validation.
"""

from __future__ import annotations

import abc
import json
import logging
import re
from typing import Any

import config

logger = logging.getLogger("agrovision.llm.provider")


class LLMProvider(abc.ABC):
    """Abstract base class for all LLM synthesis providers."""

    @abc.abstractmethod
    def generate(
        self,
        prompt: str,
        system_prompt: str | None = None,
        **kwargs: Any,
    ) -> str:
        """
        Generate a text response given a prompt and optional system prompt.

        Args:
            prompt: User-level synthesis prompt containing ML context and evidence.
            system_prompt: System-level instruction specifying closed-world constraints.
            **kwargs: Provider-specific options.

        Returns:
            str: Raw text/JSON response string.
        """
        raise NotImplementedError


# Backward-compatible alias
BaseLLMProvider = LLMProvider


class GoogleGenAIProvider(LLMProvider):
    """
    Live LLM provider backed by Google Gemini via google.generativeai.
    """

    def __init__(
        self,
        api_key: str | None = None,
        model_name: str | None = None,
        temperature: float | None = None,
        max_tokens: int | None = None,
        timeout: int | None = None,
    ) -> None:
        self.api_key = api_key or getattr(config, "LLM_API_KEY", "") or getattr(config, "GOOGLE_API_KEY", "")
        raw_model = model_name or getattr(config, "LLM_MODEL", "gemini-3.6-flash")
        # In Google Generative AI v1beta (2026), legacy 1.5/2.5 models are deprecated; route to active release
        if raw_model in ("gemini-1.5-pro", "gemini-1.5-flash", "gemini-2.5-flash", "gemini-2.5-pro"):
            self.model_name = "gemini-3.6-flash"
        else:
            self.model_name = raw_model
        self.temperature = temperature if temperature is not None else getattr(config, "LLM_TEMPERATURE", 0.1)
        self.max_tokens = max_tokens if max_tokens is not None else getattr(config, "LLM_MAX_TOKENS", 2048)
        self.timeout = timeout if timeout is not None else getattr(config, "LLM_TIMEOUT", 30)

        if not self.api_key:
            raise ValueError("GoogleGenAIProvider requires a non-empty API key.")

        try:
            import google.generativeai as genai
            genai.configure(api_key=self.api_key)
            self._genai = genai
        except ImportError as exc:
            raise ImportError(
                "The 'google-generativeai' package is required for GoogleGenAIProvider. "
                "Install it via pip install google-generativeai."
            ) from exc

    def generate(
        self,
        prompt: str,
        system_prompt: str | None = None,
        **kwargs: Any,
    ) -> str:
        """Call Google Gemini API to generate structured content."""
        # Support alternative signature generate(system_prompt, user_prompt)
        user_prompt = kwargs.get("user_prompt") or prompt
        sys_prompt = kwargs.get("system_prompt") or system_prompt

        models_to_try = [self.model_name]
        for fallback in ("gemini-3.5-flash", "gemini-3.5-flash-lite", "gemini-3.6-flash"):
            if fallback not in models_to_try:
                models_to_try.append(fallback)

        last_clean_err = ""
        for m_name in models_to_try:
            try:
                model_kwargs: dict[str, Any] = {"model_name": m_name}
                if sys_prompt:
                    model_kwargs["system_instruction"] = sys_prompt

                model = self._genai.GenerativeModel(**model_kwargs)

                generation_config = self._genai.types.GenerationConfig(
                    temperature=self.temperature,
                    max_output_tokens=self.max_tokens,
                    response_mime_type="application/json",
                )

                response = model.generate_content(
                    user_prompt,
                    generation_config=generation_config,
                    request_options={"timeout": self.timeout},
                )

                if response and response.text:
                    if self.model_name != m_name:
                        self.model_name = m_name
                    return response.text.strip()
                return ""

            except TimeoutError as texc:
                logger.error("Google Gemini request timed out after %s seconds", self.timeout)
                raise TimeoutError(f"Gemini API request timed out after {self.timeout}s") from texc
            except Exception as exc:
                clean_err = str(exc)
                if self.api_key and self.api_key in clean_err:
                    clean_err = clean_err.replace(self.api_key, "[REDACTED_API_KEY]")
                last_clean_err = clean_err

                # If model is not found, deprecated, or quota exceeded, try next fallback candidate
                if any(phrase in clean_err.lower() for phrase in ("404", "not found", "no longer available", "deprecated", "429", "quota exceeded")):
                    logger.warning("Gemini model '%s' unavailable/exhausted; attempting fallback candidate...", m_name)
                    continue

                logger.error("Google Gemini generation failed: %s", clean_err)
                raise RuntimeError(f"Gemini generation error: {clean_err}") from None

        logger.error("Google Gemini generation failed across all candidate models: %s", last_clean_err)
        raise RuntimeError(f"Gemini generation error: {last_clean_err}") from None

    def __repr__(self) -> str:
        return f"GoogleGenAIProvider(model={self.model_name}, temp={self.temperature}, timeout={self.timeout})"


class OpenRouterProvider(LLMProvider):
    """
    Live LLM provider backed by OpenRouter via its OpenAI-compatible chat completions API.
    """

    def __init__(
        self,
        api_key: str | None = None,
        model_name: str | None = None,
        base_url: str | None = None,
        temperature: float | None = None,
        max_tokens: int | None = None,
        timeout: int | None = None,
        http_referer: str | None = None,
        x_title: str | None = None,
    ) -> None:
        self.api_key = (
            api_key
            or getattr(config, "OPENROUTER_API_KEY", "")
            or getattr(config, "LLM_API_KEY", "")
        )
        self.model_name = (
            model_name
            or getattr(config, "OPENROUTER_MODEL", "")
            or "openai/gpt-5"
        )
        self.base_url = (
            base_url
            or getattr(config, "OPENROUTER_BASE_URL", "")
            or "https://openrouter.ai/api/v1/chat/completions"
        )
        self.temperature = (
            temperature
            if temperature is not None
            else getattr(config, "LLM_TEMPERATURE", 0.1)
        )
        self.max_tokens = (
            max_tokens
            if max_tokens is not None
            else getattr(config, "LLM_MAX_TOKENS", 2048)
        )
        self.timeout = (
            timeout
            if timeout is not None
            else getattr(config, "LLM_TIMEOUT", 30)
        )
        self.http_referer = (
            http_referer
            if http_referer is not None
            else getattr(config, "OPENROUTER_HTTP_REFERER", "")
        )
        self.x_title = (
            x_title
            if x_title is not None
            else getattr(config, "OPENROUTER_X_TITLE", "AgroVision AI")
        )

        if not self.api_key:
            raise ValueError("OpenRouterProvider requires a non-empty API key.")

    def _redact_key(self, text: str) -> str:
        """Redact API key from any error message or log string."""
        if self.api_key and self.api_key in text:
            return text.replace(self.api_key, "[REDACTED_API_KEY]")
        return text

    def generate(
        self,
        prompt: str,
        system_prompt: str | None = None,
        **kwargs: Any,
    ) -> str:
        """
        Call OpenRouter chat completions API to generate structured content.

        Args:
            prompt: User synthesis prompt.
            system_prompt: Optional system prompt with closed-world constraints.
            **kwargs: Extra parameters (user_prompt, system_prompt).

        Returns:
            str: Raw text/JSON response string.
        """
        import requests

        user_prompt = kwargs.get("user_prompt") or prompt
        sys_prompt = kwargs.get("system_prompt") or system_prompt

        messages: list[dict[str, str]] = []
        if sys_prompt:
            messages.append({"role": "system", "content": sys_prompt})
        messages.append({"role": "user", "content": user_prompt})

        payload: dict[str, Any] = {
            "model": self.model_name,
            "messages": messages,
            "max_tokens": self.max_tokens,
            "temperature": self.temperature,
            "response_format": {"type": "json_object"},
        }

        headers: dict[str, str] = {
            "Authorization": f"Bearer {self.api_key}",
            "Content-Type": "application/json",
        }
        if self.http_referer:
            headers["HTTP-Referer"] = self.http_referer
        if self.x_title:
            headers["X-Title"] = self.x_title

        try:
            response = requests.post(
                self.base_url,
                json=payload,
                headers=headers,
                timeout=self.timeout,
            )
            # If model rejects response_format (some models return 400), retry without it
            if response.status_code == 400 and "response_format" in response.text.lower():
                logger.info(
                    "OpenRouter model '%s' does not support response_format; retrying without it.",
                    self.model_name,
                )
                payload_no_rf = dict(payload)
                payload_no_rf.pop("response_format", None)
                response = requests.post(
                    self.base_url,
                    json=payload_no_rf,
                    headers=headers,
                    timeout=self.timeout,
                )
        except requests.exceptions.Timeout as texc:
            logger.error("OpenRouter request timed out after %s seconds", self.timeout)
            raise TimeoutError(f"OpenRouter API request timed out after {self.timeout}s") from texc
        except requests.exceptions.ConnectionError as cexc:
            clean_err = self._redact_key(str(cexc))
            logger.error("OpenRouter connection failed: %s", clean_err)
            raise RuntimeError(f"OpenRouter connection failed: {clean_err}") from cexc
        except requests.exceptions.RequestException as rexc:
            clean_err = self._redact_key(str(rexc))
            logger.error("OpenRouter request failed: %s", clean_err)
            raise RuntimeError(f"OpenRouter request failed: {clean_err}") from rexc

        # Handle HTTP error status codes
        if response.status_code != 200:
            clean_body = self._redact_key(response.text[:300])
            logger.error("OpenRouter returned HTTP %d: %s", response.status_code, clean_body)

            if response.status_code == 401:
                raise RuntimeError(
                    f"OpenRouter authentication failed (401): Invalid or missing API key. {clean_body}"
                )
            if response.status_code == 402:
                raise RuntimeError(
                    f"OpenRouter payment required (402): Insufficient account credits or token budget exceeded. {clean_body}"
                )
            if response.status_code == 403:
                raise RuntimeError(
                    f"OpenRouter access forbidden (403): Check model permissions or account limits. {clean_body}"
                )
            if response.status_code == 429:
                raise RuntimeError(
                    f"OpenRouter rate limit exceeded (429): Quota exhausted or rate limited. {clean_body}"
                )
            if response.status_code >= 500:
                raise RuntimeError(
                    f"OpenRouter server error ({response.status_code}): Service temporarily unavailable. {clean_body}"
                )
            raise RuntimeError(
                f"OpenRouter API error ({response.status_code}): {clean_body}"
            )

        # Parse JSON response
        try:
            data = response.json()
        except Exception as jexc:
            clean_text = self._redact_key(response.text[:200])
            logger.error("OpenRouter returned malformed JSON: %s", clean_text)
            raise RuntimeError(f"OpenRouter returned malformed JSON: {clean_text}") from jexc

        if not isinstance(data, dict):
            raise RuntimeError("OpenRouter returned non-dictionary JSON response.")

        if "error" in data and data["error"]:
            err_msg = self._redact_key(str(data["error"]))
            raise RuntimeError(f"OpenRouter returned error: {err_msg}")

        if "choices" not in data:
            raise RuntimeError("OpenRouter response missing 'choices' field.")

        choices = data["choices"]
        if not isinstance(choices, list) or len(choices) == 0:
            raise RuntimeError("OpenRouter response contains empty 'choices' list.")

        choice = choices[0]
        if not isinstance(choice, dict):
            raise RuntimeError("OpenRouter choice item is not a dictionary.")

        if "message" not in choice:
            raise RuntimeError("OpenRouter response missing 'message' in choice.")

        message = choice["message"]
        if not isinstance(message, dict):
            raise RuntimeError("OpenRouter message item is not a dictionary.")

        if "content" not in message:
            raise RuntimeError("OpenRouter response missing 'content' in message.")

        content = message["content"]
        if content is None or not str(content).strip():
            raise RuntimeError("OpenRouter response contains empty content.")

        return str(content).strip()

    def __repr__(self) -> str:
        return f"OpenRouterProvider(model={self.model_name}, temp={self.temperature}, timeout={self.timeout})"


class MockLLMProvider(LLMProvider):
    """
    Deterministic, closed-world grounded Mock LLM provider for offline testing, CI, and validation.
    Parses synthesis prompts and synthesizes strictly grounded JSON responses adhering
    to closed-world constraints.
    """

    def __init__(
        self,
        custom_response: str | None = None,
        simulate_error: Exception | None = None,
        simulate_timeout: bool = False,
    ) -> None:
        self.custom_response: str | None = custom_response
        self.simulate_error: Exception | None = simulate_error
        self.simulate_timeout: bool = simulate_timeout
        self.call_count: int = 0
        self.last_prompt: str | None = None
        self.last_system_prompt: str | None = None

    def set_response(self, response_str: str | None) -> None:
        """Set a fixed custom response (e.g. for testing invalid JSON or hallucination)."""
        self.custom_response = response_str

    def set_error(self, error: Exception | None) -> None:
        """Set an exception to raise during generate() (for testing API failure)."""
        self.simulate_error = error

    def set_timeout(self, timeout: bool) -> None:
        """Configure provider to simulate timeout."""
        self.simulate_timeout = timeout

    def generate(
        self,
        prompt: str,
        system_prompt: str | None = None,
        **kwargs: Any,
    ) -> str:
        """Generate deterministic grounded response adhering strictly to prompt contents."""
        self.call_count += 1
        self.last_prompt = prompt
        self.last_system_prompt = system_prompt

        if self.simulate_timeout:
            raise TimeoutError("Mock provider simulated timeout error")

        if self.simulate_error is not None:
            raise self.simulate_error

        if self.custom_response is not None:
            return self.custom_response

        # Parse Prompt Sections
        crop_match = re.search(r"Target Crop:\s*([^\n]+)", prompt)
        crop = crop_match.group(1).strip() if crop_match else "Unknown"

        disease_match = re.search(r"Predicted Disease:\s*([^(\n]+)(?:\(Model Confidence:\s*([0-9.]+)\))?", prompt)
        predicted_disease = None
        confidence = None
        if disease_match:
            d_val = disease_match.group(1).strip()
            if d_val and d_val.lower() != "none":
                predicted_disease = d_val
            c_val = disease_match.group(2)
            if c_val:
                try:
                    confidence = float(c_val.strip())
                except ValueError:
                    pass

        # Check alternative predictions
        alt_preds: list[dict[str, Any]] = []
        alts_match = re.search(r"Model Alternative Predictions:\s*([^\n]+)", prompt)
        if alts_match:
            alts_raw = alts_match.group(1).strip()
            if alts_raw and alts_raw.lower() != "none provided":
                for part in alts_raw.split(","):
                    if ":" in part:
                        d_name, d_conf = part.split(":", 1)
                        try:
                            alt_preds.append({
                                "disease": d_name.strip(),
                                "confidence": round(float(d_conf.strip()), 4),
                            })
                        except ValueError:
                            pass

        # Check evidence availability
        is_insufficient = (
            "NO VERIFIED EVIDENCE AVAILABLE" in prompt
            or "Evidence Validation Status: insufficient_evidence" in prompt
        )

        if is_insufficient:
            response_dict = {
                "crop": crop,
                "predicted_disease": predicted_disease,
                "confidence": confidence,
                "alternative_predictions": alt_preds,
                "explanation": "",
                "symptoms": [],
                "cause": None,
                "why_it_may_occur": "",
                "treatment": [],
                "prevention": [],
                "crop_management": [],
                "uncertainty": "Insufficient verified evidence is available to provide a grounded agricultural recommendation.",
                "evidence": [],
            }
            return json.dumps(response_dict, indent=2)

        # Extract verified evidence items from Section B
        # Format: [1] Candidate ID: ... | Source: source (Page X, Doc: doc)
        #             Content: "..."
        evidence_pattern = re.compile(
            r"\[(\d+)\]\s*Candidate ID:\s*([^|\n]+)\|\s*Source:\s*([^(]+)\((?:Page\s*([^,\n]+))?,\s*Doc:\s*([^)]+)\)(?:[^\n]*)\n\s*Content:\s*\"([^\"]+)\"",
            re.MULTILINE,
        )

        extracted_evidence: list[dict[str, Any]] = []
        combined_text = ""

        for m in evidence_pattern.finditer(prompt):
            cand_id = m.group(2).strip()
            source = m.group(3).strip()
            page_raw = m.group(4).strip() if m.group(4) else None
            page = int(page_raw) if page_raw and page_raw.isdigit() else None
            doc_id = m.group(5).strip()
            content = m.group(6).strip()

            combined_text += " " + content
            extracted_evidence.append({
                "source": source,
                "document_id": doc_id if doc_id != "N/A" else None,
                "page": page,
                "content": content,
                "source_type": ["vector", "bm25"] if "vector" in cand_id or "bm25" in cand_id else ["graph"],
                "candidate_id": cand_id,
            })

        combined_lower = combined_text.lower()

        # Grounded cause extraction: ONLY if evidence explicitly mentions causal organism
        cause = None
        if "alternaria solani" in combined_lower:
            cause = "Alternaria solani (fungus)"
        elif "exserohilum turcicum" in combined_lower or "turcicum" in combined_lower:
            cause = "Exserohilum turcicum (fungus)"
        elif "bipolaris oryzae" in combined_lower:
            cause = "Bipolaris oryzae (fungus)"
        elif any(k in combined_lower for k in ("pathogen", "caused by", "causal agent", "fungus", "fungal")):
            if "fungus" in combined_lower or "fungal" in combined_lower:
                cause = "Fungal pathogen"
            elif "bacterium" in combined_lower or "bacterial" in combined_lower:
                cause = "Bacterial pathogen"

        # Grounded symptoms extraction: ONLY if evidence mentions symptoms
        symptoms: list[str] = []
        has_symptom_evidence = any(
            k in combined_lower for k in ("symptom", "target", "ring", "spot", "lesion", "blight", "yellow", "chlorotic")
        )
        if has_symptom_evidence:
            if "target" in combined_lower or "concentric" in combined_lower:
                symptoms.append("Concentric rings producing target-board pattern on leaves")
            if "brown spot" in combined_lower or "dark spot" in combined_lower:
                symptoms.append("Dark brown circular to irregular foliar spots")
            if "lesion" in combined_lower:
                symptoms.append("Elongated elliptical grayish-green or tan lesions")
            if "yellow" in combined_lower or "chlorotic" in combined_lower:
                symptoms.append("Yellow chlorotic halos surrounding lesions")
            if not symptoms and "leaf" in combined_lower:
                symptoms.append("Foliar symptoms visible on lower and older leaves")

        # Grounded treatments extraction: ONLY if evidence mentions treatments/chemicals
        treatments: list[dict[str, Any]] = []
        has_treatment_evidence = any(
            k in combined_lower
            for k in ("spray", "mancozeb", "chlorothalonil", "copper", "fungicide", "treated_with", "treatment", "chemical")
        )

        doc_source_ref = extracted_evidence[0]["source"] if extracted_evidence else "Verified Agricultural Knowledge Base"
        doc_page_ref = f" (Page {extracted_evidence[0]['page']})" if extracted_evidence and extracted_evidence[0].get("page") else ""

        if has_treatment_evidence:
            if "mancozeb" in combined_lower:
                # Check dosage strictly in evidence text
                dose_m = re.search(r"(\d+(?:\.\d+)?\s*(?:g|kg|ml|l|%|grams)(?:\/[^\s.,;]+)?)", combined_text, re.IGNORECASE)
                dose_str = dose_m.group(1).strip() if dose_m else "Not specified in verified evidence"
                treatments.append({
                    "treatment": "Foliar fungicide application with protective contact fungicide Mancozeb",
                    "chemical": "Mancozeb",
                    "dosage": dose_str,
                    "source": f"{doc_source_ref}{doc_page_ref}",
                })

            if "chlorothalonil" in combined_lower:
                dose_m = re.search(r"(\d+(?:\.\d+)?\s*(?:g|kg|ml|l|%|grams)(?:\/[^\s.,;]+)?)", combined_text, re.IGNORECASE)
                dose_str = dose_m.group(1).strip() if dose_m else "Not specified in verified evidence"
                treatments.append({
                    "treatment": "Apply broad-spectrum protectant fungicide Chlorothalonil",
                    "chemical": "Chlorothalonil",
                    "dosage": dose_str,
                    "source": f"{doc_source_ref}{doc_page_ref}",
                })

            if "copper" in combined_lower:
                treatments.append({
                    "treatment": "Apply copper-based fungicide spray",
                    "chemical": "Copper oxychloride",
                    "dosage": "Not specified in verified evidence",
                    "source": f"{doc_source_ref}{doc_page_ref}",
                })

            if not treatments and any(k in combined_lower for k in ("fungicide", "spray", "treatment")):
                treatments.append({
                    "treatment": "Apply approved fungicidal spray as specified in field guidelines",
                    "chemical": None,
                    "dosage": "Not specified in verified evidence",
                    "source": f"{doc_source_ref}{doc_page_ref}",
                })

        # Grounded prevention & crop management
        prevention: list[str] = []
        if any(k in combined_lower for k in ("rotation", "resistant", "debris", "sanitation")):
            if "rotation" in combined_lower:
                prevention.append("Practice 2 to 3 year crop rotation with non-solanaceous crops")
            if "resistant" in combined_lower:
                prevention.append("Plant resistant or tolerant certified seed varieties")
            if "debris" in combined_lower or "sanitation" in combined_lower:
                prevention.append("Collect and destroy infected crop residues after harvest")

        crop_mgmt: list[str] = []
        if any(k in combined_lower for k in ("spacing", "air", "mulch", "soil", "drainage", "irrigation", "ph")):
            if "spacing" in combined_lower or "air" in combined_lower:
                crop_mgmt.append("Maintain adequate plant spacing to ensure good air circulation")
            if "mulch" in combined_lower:
                crop_mgmt.append("Apply organic or plastic mulch to prevent soil splashing onto foliage")
            if "soil" in combined_lower or "drainage" in combined_lower or "ph" in combined_lower:
                crop_mgmt.append("Ensure well-drained loamy soil with optimal pH for crop cultivation")

        # Explanation & why it may occur
        explanation = ""
        if combined_text.strip():
            if predicted_disease:
                explanation = f"Foliar infection affecting {crop} documented in verified agricultural evidence."
            else:
                explanation = f"Agronomic management and cultivation guidelines for {crop} documented in verified evidence."

        why_it_may_occur = ""
        if any(k in combined_lower for k in ("warm", "humid", "moist", "rain", "temperature", "wetness")):
            why_it_may_occur = "Pathogen thrives under warm temperatures and prolonged leaf wetness or high relative humidity."

        # Uncertainty: check confidence, evidence sufficiency, and conflict
        uncertainty_parts: list[str] = []
        if confidence is not None and confidence < 0.70:
            uncertainty_parts.append(
                f"Model prediction confidence ({confidence:.2f}) is below 0.70; preliminary diagnostic hypothesis requires field validation."
            )
        elif predicted_disease:
            uncertainty_parts.append("Diagnosis based on verified knowledge base evidence.")
        else:
            uncertainty_parts.append("Advisory based on verified knowledge base evidence.")

        # Check conflicts in Section C
        if "potential conflict(s) detected" in prompt or "CRITICAL:" in prompt:
            uncertainty_parts.append(
                "The verified evidence contains conflicting information for this recommendation. "
                "Consult local agricultural extension services."
            )

        response_dict = {
            "crop": crop,
            "predicted_disease": predicted_disease,
            "confidence": confidence,
            "alternative_predictions": alt_preds,
            "explanation": explanation,
            "symptoms": symptoms,
            "cause": cause,
            "why_it_may_occur": why_it_may_occur,
            "treatment": treatments,
            "prevention": prevention,
            "crop_management": crop_mgmt,
            "uncertainty": " ".join(uncertainty_parts),
            "evidence": extracted_evidence,
        }

        return json.dumps(response_dict, indent=2)

    def __repr__(self) -> str:
        return f"MockLLMProvider(calls={self.call_count})"


def get_llm_provider(
    provider_name: str | None = None,
    api_key: str | None = None,
    model_name: str | None = None,
    timeout: int | None = None,
    temperature: float | None = None,
    max_tokens: int | None = None,
) -> LLMProvider:
    """
    Factory to obtain the configured LLM synthesis provider.

    Args:
        provider_name: Override provider ('google', 'gemini', 'openrouter', 'mock').
        api_key: Override API key.
        model_name: Override model name.
        timeout: Override request timeout in seconds.
        temperature: Override generation temperature.
        max_tokens: Override max output tokens.

    Returns:
        LLMProvider: Configured provider instance.
    """
    selected = (provider_name or getattr(config, "LLM_PROVIDER", "google")).strip().lower()
    resolved_key = api_key if api_key is not None else (getattr(config, "LLM_API_KEY", "") or getattr(config, "GOOGLE_API_KEY", ""))

    if selected in ("google", "gemini"):
        if resolved_key:
            logger.info("Initializing GoogleGenAIProvider with configured API key.")
            return GoogleGenAIProvider(
                api_key=resolved_key,
                model_name=model_name,
                timeout=timeout,
                temperature=temperature,
                max_tokens=max_tokens,
            )
        else:
            logger.info(
                "LLM_API_KEY / GOOGLE_API_KEY not found in environment; falling back to MockLLMProvider for offline execution."
            )
            return MockLLMProvider()

    if selected == "openrouter":
        openrouter_key = (
            api_key
            if api_key is not None
            else (getattr(config, "OPENROUTER_API_KEY", "") or getattr(config, "LLM_API_KEY", ""))
        )
        if openrouter_key:
            logger.info("Initializing OpenRouterProvider with configured API key.")
            return OpenRouterProvider(
                api_key=openrouter_key,
                model_name=model_name or getattr(config, "OPENROUTER_MODEL", "openai/gpt-5"),
                timeout=timeout,
                temperature=temperature,
                max_tokens=max_tokens,
            )
        else:
            logger.info(
                "OPENROUTER_API_KEY not found in environment; falling back to MockLLMProvider for offline execution."
            )
            return MockLLMProvider()

    if selected == "mock":
        return MockLLMProvider()

    logger.warning("Unrecognized LLM provider '%s'; defaulting to MockLLMProvider.", selected)
    return MockLLMProvider()

