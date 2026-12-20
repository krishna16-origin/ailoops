import json
import os
import pathlib
import unittest
from unittest import mock

import httpx

os.environ.setdefault("NVIDIA_API_KEY", "test-key")

import omni_vision
import rag_engine

OMNI_ID = "nvidia/nemotron-3-nano-omni-30b-a3b-reasoning"


def _ok(text, reasoning=None):
    message = {"content": text}
    if reasoning:
        message["reasoning"] = reasoning
    return {"choices": [{"message": message, "finish_reason": "stop"}]}


def _status_error(code):
    req = httpx.Request("POST", omni_vision.OMNI_URL)
    return httpx.HTTPStatusError("boom", request=req, response=httpx.Response(code, request=req))


class PayloadTests(unittest.TestCase):
    def test_image_payload_uses_image_url_data_uri(self):
        part = omni_vision.build_media_part("image", b"abc", "image/jpeg")
        self.assertEqual(part["type"], "image_url")
        self.assertTrue(part["image_url"]["url"].startswith("data:image/jpeg;base64,"))
        payload = omni_vision.build_payload("hi", part, thinking=False, max_tokens=100)
        self.assertEqual(payload["model"], OMNI_ID)
        self.assertEqual(payload["chat_template_kwargs"], {"enable_thinking": False})
        self.assertFalse(payload["stream"])

    def test_video_payload_uses_video_url_data_uri(self):
        part = omni_vision.build_media_part("video", b"abc", "video/mp4")
        self.assertEqual(part["type"], "video_url")
        self.assertTrue(part["video_url"]["url"].startswith("data:video/mp4;base64,"))

    def test_thinking_payload_sets_budget_not_disable_flag(self):
        part = omni_vision.build_media_part("image", b"x", "image/jpeg")
        payload = omni_vision.build_payload("hi", part, thinking=True, max_tokens=9000)
        kwargs = payload["chat_template_kwargs"]
        self.assertIn("reasoning_budget", kwargs)
        self.assertTrue(kwargs["enable_thinking"])
        self.assertNotIn("reasoning_budget", payload)

    def test_plain_payload_has_no_extras(self):
        part = omni_vision.build_media_part("image", b"x", "image/jpeg")
        payload = omni_vision.build_payload("hi", part, thinking=False, max_tokens=100, with_extras=False)
        self.assertNotIn("chat_template_kwargs", payload)
        self.assertNotIn("reasoning_budget", payload)


class ExtractAnswerTests(unittest.TestCase):
    def test_returns_content_not_reasoning(self):
        self.assertEqual(omni_vision.extract_answer(_ok("The answer", reasoning="secret chain of thought")), "The answer")

    def test_strips_inline_think_block(self):
        self.assertEqual(omni_vision.extract_answer(_ok("<think>hmm</think>Final")), "Final")

    def test_unterminated_think_is_not_an_answer(self):
        self.assertIsNone(omni_vision.extract_answer(_ok("<think>ran out of tokens")))

    def test_empty_content_is_none(self):
        self.assertIsNone(omni_vision.extract_answer(_ok("")))
        self.assertIsNone(omni_vision.extract_answer({}))


class AnalyzeTests(unittest.IsolatedAsyncioTestCase):
    async def test_success_returns_text(self):
        with mock.patch.object(omni_vision, "_post", new=mock.AsyncMock(return_value=_ok("a cat"))) as post:
            out = await omni_vision.analyze(b"img", "image", "image/jpeg", "describe")
        self.assertEqual(out, "a cat")
        sent = post.await_args.args[0]
        self.assertEqual(sent["messages"][0]["content"][0]["type"], "image_url")

    async def test_retries_without_extras_on_422(self):
        post = mock.AsyncMock(side_effect=[_status_error(422), _ok("ok")])
        with mock.patch.object(omni_vision, "_post", new=post):
            out = await omni_vision.analyze(b"img", "image", "image/jpeg", "describe")
        self.assertEqual(out, "ok")
        self.assertEqual(post.await_count, 2)
        self.assertIn("chat_template_kwargs", post.await_args_list[0].args[0])
        self.assertNotIn("chat_template_kwargs", post.await_args_list[1].args[0])

    async def test_other_http_errors_return_none(self):
        with mock.patch.object(omni_vision, "_post", new=mock.AsyncMock(side_effect=_status_error(401))):
            self.assertIsNone(await omni_vision.analyze(b"img", "image", "image/jpeg", "describe"))

    async def test_unconfigured_returns_none_without_calling(self):
        with mock.patch.dict(os.environ, {"NVIDIA_API_KEY": "demo"}), \
                mock.patch.object(omni_vision, "_post", new=mock.AsyncMock()) as post:
            self.assertIsNone(await omni_vision.analyze(b"img", "image", "image/jpeg", "describe"))
        post.assert_not_awaited()

    async def test_oversized_video_skipped(self):
        with mock.patch.object(omni_vision, "OMNI_VIDEO_MAX_BYTES", 10), \
                mock.patch.object(omni_vision, "_post", new=mock.AsyncMock()) as post:
            self.assertIsNone(await omni_vision.analyze(b"x" * 11, "video", "video/mp4", "describe"))
        post.assert_not_awaited()


class RagIntegrationTests(unittest.IsolatedAsyncioTestCase):
    def test_mp4_is_classified_as_video_and_supported(self):
        self.assertEqual(rag_engine.classify("clip.mp4", "video/mp4"), "video")
        self.assertEqual(rag_engine.classify("clip.MP4", ""), "video")
        self.assertIn(".mp4", rag_engine.ALL_SUPPORTED_EXTS)
        self.assertEqual(rag_engine.classify("pic.png", "image/png"), "image")

    async def test_image_analysis_uses_internal_model_only(self):
        with mock.patch.object(omni_vision, "analyze", new=mock.AsyncMock(return_value="omni says hi")):
            out = await rag_engine._analyze_image(_tiny_png(), "a.png")
        self.assertEqual(out, {"analysis": "omni says hi", "used_vision_model": True})

    async def test_image_failure_gives_placeholder_not_old_models(self):
        with mock.patch.object(omni_vision, "analyze", new=mock.AsyncMock(return_value=None)):
            out = await rag_engine._analyze_image(_tiny_png(), "a.png")
        self.assertFalse(out["used_vision_model"])
        self.assertIn("unavailable", out["analysis"])
        self.assertIn("8x8px", out["analysis"])

    def test_only_the_omni_model_is_configured_by_default(self):
        self.assertEqual(omni_vision.OMNI_MODEL, OMNI_ID)
        self.assertEqual(omni_vision.OMNI_FALLBACK_MODELS, [])
        self.assertEqual(rag_engine.NVIDIA_EMBED_MODELS, [])  # local embeddings unless configured

    def test_no_3_5_models_in_source(self):
        for mod in (rag_engine, omni_vision):
            src = pathlib.Path(mod.__file__).read_text(encoding="utf-8").lower()
            self.assertNotIn("3.5", src)
            self.assertNotIn("nemotron-3-embed-1b", src.replace("nemotron-3-embed-1b are gone", ""))

    def test_retired_models_are_gone_from_source(self):
        src = pathlib.Path(rag_engine.__file__).read_text(encoding="utf-8").lower()
        self.assertNotIn("llama-3.2", src)
        self.assertNotIn("nemotron-parse", src)
        self.assertNotIn("chatnvidia", src)
        self.assertNotIn("nv-embedqa-e5-v5\"", src.replace("nv-embedqa-e5-v5 was retired", ""))

    async def test_video_upload_is_indexed_and_response_hides_model(self):
        session = {}
        embed = mock.AsyncMock(side_effect=lambda texts: ([[0.1, 0.2]] * len(texts), "test"))
        with mock.patch.object(omni_vision, "analyze", new=mock.AsyncMock(return_value="OVERVIEW: a dog runs")), \
                mock.patch.object(rag_engine, "_embed_texts", new=embed):
            record = rag_engine.create_upload_record("dog.mp4", b"\x00\x00\x00 ftypmp42", "video/mp4", session)
            await rag_engine.process_upload("dog.mp4", b"\x00\x00\x00 ftypmp42", "video/mp4", session, record=record)
        self.assertEqual(record["status"], "ready")
        self.assertEqual(record["kind"], "video")
        public = json.dumps(rag_engine.list_files(session)).lower()
        self.assertNotIn("omni", public)
        self.assertNotIn("nemotron", public)
        ctx = rag_engine.get_all_text_for_files(session, [record["id"]])
        self.assertIn("(video analysis)", ctx)
        self.assertIn("a dog runs", ctx)

    async def test_build_context_adds_question_focused_answer(self):
        session = {}
        embed = mock.AsyncMock(side_effect=lambda texts: ([[0.1, 0.2]] * len(texts), "test"))
        analyze = mock.AsyncMock(side_effect=["generic upload analysis", "focused answer about the chart"])
        with mock.patch.object(omni_vision, "analyze", new=analyze), \
                mock.patch.object(rag_engine, "_embed_texts", new=embed):
            record = rag_engine.create_upload_record("chart.png", _tiny_png(), "image/png", session)
            await rag_engine.process_upload("chart.png", _tiny_png(), "image/png", session, record=record)
            text, _ = await rag_engine.build_context(session, "what does this chart show?", attachment_ids=[record["id"]])
        self.assertIn("focused answer about the chart", text)
        self.assertIn("generic upload analysis", text)
        self.assertLess(text.index("focused answer"), text.index("generic upload analysis"))
        # The focused call received the user's question.
        focused_prompt = analyze.await_args_list[-1].args[3]
        self.assertIn("what does this chart show?", focused_prompt)
        self.assertNotIn("omni", text.lower())
        self.assertNotIn("nemotron", text.lower().replace("nemotron parse", ""))

    async def test_query_time_pass_can_be_disabled(self):
        session = {}
        embed = mock.AsyncMock(side_effect=lambda texts: ([[0.1, 0.2]] * len(texts), "test"))
        analyze = mock.AsyncMock(return_value="generic upload analysis")
        with mock.patch.object(omni_vision, "analyze", new=analyze), \
                mock.patch.object(rag_engine, "_embed_texts", new=embed), \
                mock.patch.object(rag_engine, "OMNI_QUERY_TIME", False):
            record = rag_engine.create_upload_record("chart.png", _tiny_png(), "image/png", session)
            await rag_engine.process_upload("chart.png", _tiny_png(), "image/png", session, record=record)
            calls_after_upload = analyze.await_count
            await rag_engine.build_context(session, "explain", attachment_ids=[record["id"]])
        self.assertEqual(analyze.await_count, calls_after_upload)


class FallbackTests(unittest.IsolatedAsyncioTestCase):
    async def test_image_falls_back_to_backup_model_after_503(self):
        models_called = []

        async def fake_post(payload, timeout):
            models_called.append(payload["model"])
            if payload["model"] == OMNI_ID:
                raise _status_error(503)
            return _ok("from backup")

        with mock.patch.object(omni_vision, "_post", new=fake_post), \
                mock.patch.object(omni_vision, "OMNI_FALLBACK_MODELS", ["backup/model"]):
            out = await omni_vision.analyze(b"img", "image", "image/jpeg", "describe")
        self.assertEqual(out, "from backup")
        self.assertEqual(models_called[0], OMNI_ID)
        self.assertNotEqual(models_called[-1], OMNI_ID)

    async def test_bad_key_does_not_try_backup_models(self):
        post = mock.AsyncMock(side_effect=_status_error(401))
        with mock.patch.object(omni_vision, "_post", new=post):
            self.assertIsNone(await omni_vision.analyze(b"img", "image", "image/jpeg", "describe"))
        self.assertEqual(post.await_count, 1)

    async def test_video_never_uses_image_backup_models(self):
        post = mock.AsyncMock(side_effect=_status_error(503))
        with mock.patch.object(omni_vision, "_post", new=post):
            self.assertIsNone(await omni_vision.analyze(b"vid", "video", "video/mp4", "describe"))
        self.assertEqual({c.args[0]["model"] for c in post.await_args_list}, {OMNI_ID})

    async def test_post_retries_transient_503_then_succeeds(self):
        resp_503 = httpx.Response(503, request=httpx.Request("POST", omni_vision.OMNI_URL), json={"error": {"message": "x"}})
        resp_ok = httpx.Response(200, request=httpx.Request("POST", omni_vision.OMNI_URL), json=_ok("fine"))
        client = mock.MagicMock()
        client.post = mock.AsyncMock(side_effect=[resp_503, resp_503, resp_ok])
        with mock.patch.object(omni_vision, "_get_client", return_value=client), \
                mock.patch.object(omni_vision, "_RETRY_DELAYS", (0.0, 0.0, 0.0, 0.0)):
            body = await omni_vision._post({"model": "m"}, 5.0)
        self.assertEqual(omni_vision.extract_answer(body), "fine")
        self.assertEqual(client.post.await_count, 3)


class EmbeddingFallbackTests(unittest.IsolatedAsyncioTestCase):
    def setUp(self):
        rag_engine._dead_embed_models.clear()

    def tearDown(self):
        rag_engine._dead_embed_models.clear()

    def _embedder(self, error=None, dim=4):
        e = mock.MagicMock()
        if error:
            e.embed_documents.side_effect = error
        else:
            e.embed_documents.side_effect = lambda texts: [[0.1] * dim for _ in texts]
        return e

    async def test_retired_model_is_skipped_and_next_model_used(self):
        gone = Exception("[410] Gone\nThe model has reached its end of life")
        embedders = {"m1": self._embedder(gone), "m2": self._embedder(dim=7)}
        with mock.patch.object(rag_engine, "NVIDIA_EMBED_MODELS", ["m1", "m2"]), \
                mock.patch.object(rag_engine, "_get_embedder", side_effect=lambda m=None: embedders[m]):
            vecs, space = await rag_engine._embed_texts(["a", "b"])
            self.assertEqual(space, "nvidia:m2")
            self.assertEqual(len(vecs[0]), 7)
            self.assertIn("m1", rag_engine._dead_embed_models)
            await rag_engine._embed_texts(["c"])
        self.assertEqual(embedders["m1"].embed_documents.call_count, 1)  # never retried once retired

    async def test_all_models_retired_uses_local_embeddings(self):
        gone = Exception("[410] Gone")
        with mock.patch.object(rag_engine, "NVIDIA_EMBED_MODELS", ["m1"]), \
                mock.patch.object(rag_engine, "_get_embedder", return_value=self._embedder(gone)):
            _, space = await rag_engine._embed_texts(["a"])
        self.assertEqual(space, "local")

    async def test_transient_error_falls_back_to_local_without_marking_dead(self):
        with mock.patch.object(rag_engine, "NVIDIA_EMBED_MODELS", ["m1", "m2"]), \
                mock.patch.object(rag_engine, "_get_embedder", return_value=self._embedder(Exception("[503] busy"))):
            _, space = await rag_engine._embed_texts(["a"])
        self.assertEqual(space, "local")
        self.assertEqual(rag_engine._dead_embed_models, set())


class RetrievalRobustnessTests(unittest.IsolatedAsyncioTestCase):
    def _session(self, space, vector):
        return {"rag_chunks": [{
            "id": "c1", "file_id": "f1", "filename": "notes.txt", "kind": "text", "page": None,
            "text": "the invoice total is 4200 dollars", "vector": vector, "space": space,
        }]}

    async def test_old_embedding_space_does_not_crash_and_falls_back_to_lexical(self):
        # Chunk embedded by a retired model (different dimension) must not break retrieval.
        session = self._session("nvidia:nvidia/nv-embedqa-e5-v5", [0.1] * 1024)
        rag_engine._dead_embed_models.add("nvidia/nv-embedqa-e5-v5")
        self.addCleanup(rag_engine._dead_embed_models.discard, "nvidia/nv-embedqa-e5-v5")
        out = await rag_engine.retrieve(session, "what is the invoice total")
        self.assertEqual(len(out), 1)
        self.assertGreater(out[0]["score"], 0)

    async def test_dimension_mismatch_in_current_space_falls_back(self):
        space = f"nvidia:{rag_engine.NVIDIA_EMBED_MODEL}"
        session = self._session(space, [0.1] * 1024)
        fake = mock.MagicMock()
        fake.embed_query.return_value = [0.2] * 2048
        with mock.patch.object(rag_engine, "_get_embedder", return_value=fake):
            out = await rag_engine.retrieve(session, "invoice total")
        self.assertEqual(len(out), 1)

    async def test_local_space_still_scores_semantically(self):
        vec = rag_engine._local_embed("the invoice total is 4200 dollars")
        session = self._session("local", vec)
        out = await rag_engine.retrieve(session, "invoice total dollars")
        self.assertEqual(len(out), 1)
        self.assertGreater(out[0]["score"], 0.3)


class NoFrontendLeakTests(unittest.TestCase):
    def test_frontend_never_names_the_internal_model(self):
        html = pathlib.Path(__file__).with_name("frontend").joinpath("index.html").read_text(encoding="utf-8").lower()
        self.assertNotIn("nano-omni", html)
        self.assertNotIn("nemotron-3-nano", html)
        self.assertIn(".mp4", html)  # but video files can be attached


def _tiny_png():
    import io
    from PIL import Image
    buf = io.BytesIO()
    Image.new("RGB", (8, 8), (200, 30, 30)).save(buf, format="PNG")
    return buf.getvalue()


if __name__ == "__main__":
    unittest.main()
