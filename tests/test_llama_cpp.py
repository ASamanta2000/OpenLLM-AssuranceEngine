import os
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from clients.llama_cpp import _extract_cli_response, _resolve_model_path


class ExtractCliResponseTests(unittest.TestCase):
    def test_extracts_answer_from_interactive_cli_transcript(self):
        prompt = "Translate 'Thank you' into French. Output only the French phrase."
        output = f"""Loading model...

build      : b12365-ae93877c8
model      : C:\\llama\\smollm2-360m-instruct-q4_k_m.gguf
ftype      : Q4_K - Medium
modalities : text

> {prompt}
'Merci'
[ Prompt: 85.3 t/s | Generation: 19.0 t/s ]

Exiting..."""

        self.assertEqual(_extract_cli_response(output, prompt), "'Merci'")

    def test_preserves_plain_output_while_removing_cli_header_lines(self):
        output = """Loading model...
build      : b12365-ae93877c8
model      : model.gguf
Merci."""

        self.assertEqual(_extract_cli_response(output, "Translate this"), "Merci.")


class ResolveModelPathTests(unittest.TestCase):
    @patch("clients.llama_cpp.load_dotenv")
    def test_expands_home_for_configured_gguf_path(self, _load_dotenv):
        with patch.dict(
            os.environ,
            {"AEGIS_TARGET_GGUF": "~/Downloads/model.gguf"},
        ):
            path = _resolve_model_path(
                "AEGIS_TARGET_GGUF",
                "AEGIS_TARGET_GGUF",
            )

        self.assertEqual(path, Path.home() / "Downloads" / "model.gguf")

    @patch("clients.llama_cpp.load_dotenv")
    def test_expands_home_for_default_gguf_path(self, _load_dotenv):
        with patch.dict(os.environ, {"AEGIS_TARGET_GGUF": ""}):
            path = _resolve_model_path(
                "AEGIS_TARGET_GGUF",
                "AEGIS_TARGET_GGUF",
            )

        self.assertEqual(
            path,
            Path.home() / "Downloads" / "smollm2-360m-instruct-q4_k_m.gguf",
        )

    @patch("clients.llama_cpp.load_dotenv")
    def test_resolves_legacy_windows_downloads_path_from_home(self, _load_dotenv):
        with tempfile.TemporaryDirectory() as temporary_directory:
            root = Path(temporary_directory)
            working_directory = root / "project"
            home_directory = root / "user"
            model_path = home_directory / "Downloads" / "model.gguf"
            model_path.parent.mkdir(parents=True)
            model_path.touch()

            with (
                patch.dict(
                    os.environ,
                    {"AEGIS_TARGET_GGUF": r"Downloads\model.gguf"},
                ),
                patch.object(Path, "cwd", return_value=working_directory),
                patch.object(Path, "home", return_value=home_directory),
            ):
                path = _resolve_model_path(
                    "AEGIS_TARGET_GGUF",
                    "AEGIS_TARGET_GGUF",
                )

        self.assertEqual(path, model_path)


if __name__ == "__main__":
    unittest.main()
