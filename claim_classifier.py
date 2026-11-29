from transformers import pipeline
import torch
from tqdm import tqdm


class ClaimClassifier:
    def __init__(self, model_name: str = 'valhalla/distilbart-mnli-12-3'):
        """
        Initializes a zero-shot classification pipeline.
        We use a smaller distilled model for speed unless high-end GPU is available.
        """
        device = 0 if torch.cuda.is_available() else -1
        self.classifier = pipeline("zero-shot-classification", model=model_name, device=device)
        self.candidate_labels = ["Claim or Conclusion", "Evidence or Fact", "Legal Argument", "Background or Procedure"]
        # Zero-shot classification turns each sentence into 4 (sentence, label) pairs. The pipeline
        # runs them ONE AT A TIME unless batch_size is given, so we pass it explicitly.
        self.pair_batch_size = 16
        self._batch_kw_ok = True

    def _run(self, batch):
        if self._batch_kw_ok:
            try:
                return self.classifier(batch, self.candidate_labels, multi_label=False,
                                       batch_size=self.pair_batch_size)
            except TypeError:
                self._batch_kw_ok = False
                print("[ClaimClassifier] this transformers version does not accept batch_size here; running unbatched.")
        return self.classifier(batch, self.candidate_labels, multi_label=False)

    def classify(self, sentences: list, batch_size: int = 16, show_progress: bool = True,
                 max_chars: int = None) -> list:
        """
        Classifies sentences in batch. Returns, in the ORIGINAL order, a list of dicts with the
        highest scoring label for each sentence.

        Speed-ups (the predicted labels do not depend on them, apart from tiny floating-point
        differences between batched and unbatched maths):
          * sentences are processed shortest-first, so each batch holds similar lengths and little
            time is wasted padding short sentences up to the length of the longest one;
          * the model forward passes are batched (see pair_batch_size);
          * a progress bar shows how far along the run is.
        max_chars (default None = off): classify only the first max_chars characters of a sentence.
        This is faster for the very long run-on 'sentences' in PDFs, but it can change their label.
        """
        n = len(sentences)
        texts = [s if max_chars is None else s[:max_chars] for s in sentences]
        order = sorted(range(n), key=lambda i: len(texts[i]))       # shortest first
        results = [None] * n

        for start in tqdm(range(0, n, batch_size), desc="Classifying", disable=not show_progress):
            idxs = order[start:start + batch_size]
            preds = self._run([texts[i] for i in idxs])
            if isinstance(preds, dict):                              # single-sentence edge case
                preds = [preds]
            for i, p in zip(idxs, preds):
                results[i] = {
                    "text": sentences[i],
                    "label": p['labels'][0],
                    "confidence": p['scores'][0],
                }
        return results


# Singleton instance
_classifier_instance = None

def get_claim_classifier():
    global _classifier_instance
    if _classifier_instance is None:
        _classifier_instance = ClaimClassifier()
    return _classifier_instance
