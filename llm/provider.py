"""
LLM Provider Abstraction and Implementations for AgroVision AI.

Provides BaseLLMProvider interface, GoogleGenAIProvider for live Gemini inference,
and deterministic closed-world MockLLMProvider for offline testing and CI.
"""

from __future__ import annotations

import abc
import json
import logging
import re
from typing import Any

import config

logger = logging.getLogger("agrovision.llm.provider")


class BaseLLMProvider(abc.ABC):
    """Abstract base class for all LLM synthesis providers."""

    @abc.abstractmethod
    def generate(self, prompt: str, system_prompt: str | None = None) -> str:
        """
        Generate a text response given a prompt and optional system prompt.

        Args:
            prompt: User-level synthesis prompt containing ML context and evidence.
            system_prompt: System-level instruction specifying closed-world constraints.

        Returns:
            str: Raw text/JSON response string.
        """
        raise NotImplementedError


class GoogleGenAIProvider(BaseLLMProvider):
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
        self.model_name = model_name or getattr(config, "LLM_MODEL", "gemini-1.5-flash")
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

    def generate(self, prompt: str, system_prompt: str | None = None) -> str:
        """Call Google Gemini API to generate structured content."""
        try:
            kwargs: dict[str, Any] = {"model_name": self.model_name}
            if system_prompt:
                kwargs["system_instruction"] = system_prompt

            model = self._genai.GenerativeModel(**kwargs)

            generation_config = self._genai.types.GenerationConfig(
                temperature=self.temperature,
                max_output_tokens=self.max_tokens,
                response_mime_type="application/json",
            )

            response = model.generate_content(
                prompt,
                generation_config=generation_config,
                request_options={"timeout": self.timeout},
            )

            if response and response.text:
                return response.text.strip()
            return ""

        except Exception as exc:
            # Mask any potential API key exposure in error logs
            clean_err = str(exc)
            if self.api_key and self.api_key in clean_err:
                clean_err = clean_err.replace(self.api_key, "[REDACTED_API_KEY]")
            logger.error("Google Gemini generation failed: %s", clean_err)
            raise RuntimeError(f"Gemini generation error: {clean_err}") from None

    def __repr__(self) -> str:
        return f"GoogleGenAIProvider(model={self.model_name}, temp={self.temperature})"


class MockLLMProvider(BaseLLMProvider):
    """
    Deterministic, closed-world grounded Mock LLM provider for offline testing and CI.
    Parses synthesis prompts and synthesizes strictly grounded JSON responses.
    """

    def __init__(self, custom_response: str | None = None) -> None:
        self.custom_response: str | None = custom_response
        self.call_count: int = 0
        self.last_prompt: str | None = None
        self.last_system_prompt: str | None = None

    def set_response(self, response_str: str | None) -> None:
        """Set a fixed custom response (e.g. for testing invalid JSON or hallucination)."""
        self.custom_response = response_str

    def generate(self, prompt: str, system_prompt: str | None = None) -> str:
        """Generate deterministic grounded response adhering strictly to prompt contents."""
        self.call_count += 1
        self.last_prompt = prompt
        self.last_system_prompt = system_prompt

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
                "explanation": None,
                "symptoms": [],
                "cause": None,
                "why_it_may_occur": None,
                "treatment": [],
                "prevention": [],
                "crop_management": [],
                "uncertainty": "Insufficient verified evidence was retrieved from the knowledge base for this condition.",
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
                "document_id": doc_id,
                "page": page,
                "content": content,
                "source_type": ["vector", "bm25"] if "vector" in cand_id or "bm25" in cand_id else ["graph"],
            })

        combined_lower = combined_text.lower()

        # Extract grounded cause
        cause = None
        if "alternaria solani" in combined_lower:
            cause = "Alternaria solani (fungus)"
        elif "exserohilum turcicum" in combined_lower or "turcicum" in combined_lower:
            cause = "Exserohilum turcicum (fungus)"
        elif "fungus" in combined_lower or "fungal" in combined_lower:
            cause = "Fungal pathogen"

        # Extract grounded symptoms
        symptoms: list[str] = []
        if "target" in combined_lower or "concentric" in combined_lower:
            symptoms.append("Concentric rings producing target-board pattern on leaves")
        if "brown spots" in combined_lower or "dark spots" in combined_lower:
            symptoms.append("Dark brown circular to irregular foliar spots")
        if "lesion" in combined_lower:
            symptoms.append("Elongated elliptical grayish-green or tan lesions")
        if "yellow" in combined_lower or "chlorotic" in combined_lower:
            symptoms.append("Yellow chlorotic halos surrounding lesions")
        if not symptoms and "leaf" in combined_lower:
            symptoms.append("Foliar symptoms visible on lower and older leaves")

        # Extract grounded treatments
        treatments: list[dict[str, Any]] = []
        doc_source_ref = extracted_evidence[0]["source"] if extracted_evidence else "Verified Agricultural Knowledge Base"
        doc_page_ref = f" (Page {extracted_evidence[0]['page']})" if extracted_evidence and extracted_evidence[0].get("page") else ""

        if "mancozeb" in combined_lower:
            # Check dosage in text
            dose_m = re.search(r"(\d+(?:\.\d+)?\s*(?:g|kg|ml|l|%|grams)(?:\/[^\s.,;]+)?)", combined_text, re.IGNORECASE)
            dose_str = dose_m.group(1).strip() if dose_m else "Not specified in verified evidence"
            treatments.append({
                "treatment": "Foliar fungicide application with protective contact fungicide Mancozeb",
                "chemical": "Mancozeb",
                "dosage": dose_str,
                "source": f"{doc_source_ref}{doc_page_ref}",
            })

        if "chlorothalonil" in combined_lower:
            treatments.append({
                "treatment": "Apply broad-spectrum protectant fungicide Chlorothalonil",
                "chemical": "Chlorothalonil",
                "dosage": "Not specified in verified evidence",
                "source": f"{doc_source_ref}{doc_page_ref}",
            })

        if "copper" in combined_lower:
            treatments.append({
                "treatment": "Apply copper-based fungicide spray",
                "chemical": "Copper oxychloride",
                "dosage": "Not specified in verified evidence",
                "source": f"{doc_source_ref}{doc_page_ref}",
            })

        if not treatments and combined_text:
            treatments.append({
                "treatment": "Apply approved fungicidal spray as specified in field guidelines",
                "chemical": None,
                "dosage": "Not specified in verified evidence",
                "source": f"{doc_source_ref}{doc_page_ref}",
            })

        # Extract grounded prevention & crop management
        prevention: list[str] = []
        if "rotation" in combined_lower:
            prevention.append("Practice 2 to 3 year crop rotation with non-solanaceous crops")
        if "resistant" in combined_lower:
            prevention.append("Plant resistant or tolerant certified seed varieties")
        if "debris" in combined_lower or "sanitation" in combined_lower:
            prevention.append("Collect and destroy infected crop residues after harvest")
        if not prevention:
            prevention.append("Avoid overhead irrigation to minimize leaf wetness duration")

        crop_mgmt: list[str] = []
        if "spacing" in combined_lower or "air" in combined_lower:
            crop_mgmt.append("Maintain adequate plant spacing to ensure good air circulation")
        if "mulch" in combined_lower:
            crop_mgmt.append("Apply organic or plastic mulch to prevent soil splashing onto foliage")
        if not crop_mgmt:
            crop_mgmt.append("Monitor fields regularly during warm, humid conditions")

        # Explanation & why it may occur
        explanation = f"Foliar infection affecting {crop} documented in verified agricultural evidence."
        why_it_may_occur = None
        if "warm" in combined_lower or "humid" in combined_lower or "moist" in combined_lower or "rain" in combined_lower:
            why_it_may_occur = "Pathogen thrives under warm temperatures and prolonged leaf wetness or high relative humidity."

        # Uncertainty: check confidence and conflict
        uncertainty_parts: list[str] = []
        if confidence is not None and confidence < 0.70:
            uncertainty_parts.append(
                f"Model prediction confidence ({confidence:.2f}) is below 0.70; preliminary diagnostic hypothesis requires field validation."
            )
        else:
            uncertainty_parts.append("Diagnosis based on verified knowledge base evidence.")

        # Check conflicts in Section C
        if "potential conflict(s) detected" in prompt or "CRITICAL:" in prompt:
            uncertainty_parts.append(
                "Conflicting recommendations were detected among retrieved sources; consult local extension services before chemical application."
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
) -> BaseLLMProvider:
    """
    Factory to obtain the configured LLM synthesis provider.

    Args:
        provider_name: Override provider ('google', 'mock').
        api_key: Override API key.

    Returns:
        BaseLLMProvider: Configured provider instance.
    """
    selected = (provider_name or getattr(config, "LLM_PROVIDER", "google")).strip().lower()
    resolved_key = api_key or getattr(config, "LLM_API_KEY", "") or getattr(config, "GOOGLE_API_KEY", "")

    if selected in ("google", "gemini"):
        if resolved_key:
            logger.info("Initializing GoogleGenAIProvider with configured API key.")
            return GoogleGenAIProvider(api_key=resolved_key)
        else:
            logger.info(
                "GOOGLE_API_KEY not found in environment; falling back to MockLLMProvider for offline execution."
            )
            return MockLLMProvider()

    if selected == "mock":
        return MockLLMProvider()

    logger.warning("Unrecognized LLM provider '%s'; defaulting to MockLLMProvider.", selected)
    return MockLLMProvider()
