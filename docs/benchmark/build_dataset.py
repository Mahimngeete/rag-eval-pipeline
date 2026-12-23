"""Builds and checks the labelled question set for Final_hagrid_gesture.pdf.

Each question lists the pages that answer it, with a short quote from each page as proof.
Run from the repository root:  backend/.venv/Scripts/python.exe docs/benchmark/build_dataset.py
It reads the app database (read-only), fails if any quote is not on its page, and lists other
pages containing the same quote so that a missing label is noticed.
"""

import json
import re
import sqlite3
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
DB = HERE.parents[1] / "data" / "ragbench.db"
FILENAME = "Final_hagrid_gesture.pdf"


def norm(s: str) -> str:
    """Letters and digits only: ignores line breaks, hyphenation and column spacing."""
    return re.sub(r"[^a-z0-9]", "", s.lower())


# (id, question, expected answer, {page: (grade, quote)}, difficulty, category)
# grade 3 = answers it fully, 2 = answers most of it, 1 = partial support
Q = [
    ("q01", "What learning rate were the two models trained with?", "0.0001 for both models.",
     {15: (3, "Learning Rate 0.0001 0.0001")}, "easy", "table"),
    ("q02", "How many samples were processed together in each training step?", "The batch size was 32.",
     {15: (3, "Batch Size 32 32")}, "medium", "table"),
    ("q03", "How many passes over the training data were made?", "10 epochs for both models.",
     {15: (3, "Epochs 10 10")}, "medium", "table"),
    ("q04", "Which optimizer updated the model weights?", "Adam.",
     {14: (3, "performed using the Adam optimizer"), 15: (3, "Optimizer Adam Adam")}, "easy", "method"),
    ("q05", "What loss function was minimised during training?", "Cross-entropy loss.",
     {14: (3, "using the Cross-Entropy Loss"), 15: (3, "Loss Function Cross-Entropy")}, "easy", "method"),
    ("q06", "What resolution were the pictures scaled to before training?", "224 x 224 pixels.",
     {11: (3, "resized to a fixed resolution of 224"), 15: (3, "Input Resolution 224")}, "easy", "method"),
    ("q07", "How was the data divided between training, validation and testing?", "70% training, 15% validation, 15% testing.",
     {1: (3, "70:15:15 ratio"), 9: (3, "70:15:15 ratio"), 11: (3, "Training Set: 70%"),
      15: (3, "Dataset Split 70:15:15")}, "easy", "dataset"),
    ("q08", "How big is the complete HaGRID dataset?", "About 550,000 annotated images.",
     {6: (3, "approximately 550,000 annotated"), 11: (3, "approximately 550,000 annotated")}, "easy", "dataset"),
    ("q09", "How many gesture categories does the full original HaGRID have?", "18 gesture categories.",
     {6: (3, "spanning 18 gesture categories")}, "medium", "dataset"),
    ("q10", "Which random image transformations were used to make the model generalise better?",
     "Random horizontal flip, random rotation, random resized crop, random affine transformation, and minor translation and scaling.",
     {12: (3, "Random Horizontal Flip")}, "medium", "method"),
    ("q11", "Were the validation and test images also augmented?", "No, augmentation was applied only to the training set, to keep evaluation unbiased.",
     {12: (3, "No augmentation was applied to the validation")}, "easy", "method"),
    ("q12", "Which gestures does ResNet-50 mix up with each other?",
     "Visually similar pairs: peace and peace_inverted, stop and stop_inverted, two_up and two_up_inverted.",
     {18: (3, "peace and peace_inverted")}, "medium", "results"),
    ("q13", "By how many percentage points did the better model win on accuracy?",
     "1.20 percentage points: ResNet-50 reached 93.72% and Swin Transformer 92.52%.",
     {16: (3, "1.20 percentage points higher"), 1: (2, "an accuracy of 93.72%, precision"),
      9: (2, "accuracy of 93.72% compared with 92.52%"), 21: (2, "accuracy of 93.72%, precision"),
      23: (2, "accuracy of 93.72%, precision")}, "medium", "results"),
    ("q14", "What F1-score did the Swin Transformer reach?", "92.51%.",
     {1: (3, "F1-score of 92.51%"), 16: (3, "Swin Transformer 92.52 92.64 92.52 92.51"),
      21: (3, "F1-score of 92.51%"), 23: (3, "F1-score of 92.51%")}, "easy", "results"),
    ("q15", "Which published method in the literature comparison has the highest accuracy?", "Lightweight VGG16-RF, with 99.98%.",
     {21: (3, "Lightweight VGG16-RF 99.98")}, "medium", "table"),
    ("q16", "What accuracy was reported for the earlier support vector machine approach?", "93.40%.",
     {21: (3, "SVM 93.40")}, "medium", "table"),
    ("q17", "Why is it unfair to rank these models directly against numbers from other papers?",
     "The other studies used different datasets, gesture categories, acquisition conditions, preprocessing and evaluation protocols.",
     {21: (3, "different datasets, gesture categories, acquisition conditions"), 8: (1, "make objective comparisons across studies difficult")}, "medium", "results"),
    ("q18", "What does NR stand for in the comparison table?", "The metric was not reported in the original publication.",
     {21: (3, "NR denotes that the corresponding evaluation metric was not reported")}, "easy", "table"),
    ("q19", "What are the weaknesses of this study according to its authors?",
     "It used only a subset of HaGRID, compared only two architectures, and tested static images without measuring latency, throughput, memory or energy use.",
     {24: (3, "only two deep learning architectures were investigated")}, "medium", "discussion"),
    ("q20", "What do the authors plan or suggest doing next?",
     "Real-time recognition on video, lightweight and hybrid CNN-transformer models, deployment on mobile, embedded and IoT devices, and integration with robots.",
     {24: (3, "processing continuous video streams")}, "medium", "discussion"),
    ("q21", "Which model should I pick for a device with little computing power?", "ResNet-50, because of its accuracy and computational efficiency.",
     {23: (3, "suitable for resource-constrained"), 22: (1, "Lower computational complexity")}, "medium", "discussion"),
    ("q22", "How does the Swin Transformer exchange information between separate windows?",
     "It computes attention inside local windows and progressively shifts the window boundaries.",
     {6: (3, "progressively shifts window boundaries"), 13: (3, "progressively shifts window boundaries")}, "medium", "architecture"),
    ("q23", "What is the mathematical formula for self-attention?", "Attention(Q, K, V) = Softmax(QK^T / sqrt(d_k)) V.",
     {13: (3, "Attention(Q, K, V ) = Softmax")}, "medium", "architecture"),
    ("q24", "Why do shortcut connections make very deep networks easier to train?",
     "They let gradients propagate efficiently and reduce the vanishing gradient problem.",
     {12: (3, "efficient gradient propagation during training"), 3: (3, "mitigating vanishing gradient problems"),
      5: (2, "facilitate the training of substantially deeper")}, "medium", "architecture"),
    ("q25", "Which hand-designed image descriptors were used before deep learning?", "HOG, LBP and SIFT.",
     {4: (3, "Histogram of Oriented Gradients")}, "easy", "background"),
    ("q26", "Why did the older handcrafted methods fail outside the lab?",
     "They were sensitive to lighting, background clutter, occlusion and hand orientation, and adapted poorly to real conditions.",
     {4: (3, "highly sensitive to illumination changes"), 3: (3, "struggled under variations in illumination"),
      7: (2, "struggle in complex real-world environments")}, "medium", "background"),
    ("q27", "At which institute did the authors do their research internship?", "Maulana Azad National Institute of Technology (MANIT), Bhopal.",
     {1: (3, "Maulana Azad National Institute of Technology")}, "easy", "background"),
    ("q28", "Which university are the authors from?", "Medi-Caps University, Indore, India.",
     {1: (3, "Medi-Caps University")}, "easy", "background"),
    ("q29", "What kind of muscle signal did Montazerin and colleagues use for gesture recognition?",
     "High-density surface electromyography (HD-sEMG).",
     {5: (3, "high-density surface electromyography"), 8: (2, "HD-sEMG"), 24: (3, "High-Density Surface EMG Signals")}, "medium", "background"),
    ("q30", "Why can Vision Transformers overfit when there is not much data?",
     "They have weaker inductive biases than CNNs and generally need large training datasets.",
     {5: (3, "weaker inductive biases compared with CNNs"), 6: (2, "fine-tuned on relatively small datasets")}, "hard", "background"),
    ("q31", "How were pixel values normalised?",
     "With ImageNet statistics: subtract the mean and divide by the standard deviation.",
     {11: (3, "normalized using ImageNet normalization"), 12: (2, "represents the mean pixel value")}, "medium", "method"),
    ("q32", "What is the benefit of normalising the inputs?", "Better numerical stability and faster convergence.",
     {12: (3, "Normalization improves numerical stability")}, "easy", "method"),
    ("q33", "What are the benefits of starting from pretrained weights instead of from scratch?",
     "Faster convergence, less training time, better features and better generalisation.",
     {14: (3, "Faster convergence"), 23: (2, "improve training efficiency and generalization capability")}, "medium", "method"),
    ("q34", "Which saved version of each model was used for the final test?", "The one with the highest validation accuracy.",
     {14: (3, "achieving the highest validation accuracy was retained")}, "hard", "method"),
    ("q35", "How many output neurons does the replaced classification layer have?", "17, one per gesture class.",
     {13: (3, "containing 17 output neurons"), 14: (3, "containing 17 output neurons"),
      10: (2, "modified to accommodate the 17 gesture classes")}, "easy", "architecture"),
    ("q36", "What are the main stages of the proposed framework?",
     "Dataset preparation, data preprocessing, data augmentation, transfer learning-based model development and performance evaluation.",
     {9: (3, "1. Dataset Preparation")}, "easy", "method"),
    ("q37", "How can gesture recognition help in hospitals?",
     "Rehabilitation support, touch-free interaction with medical equipment and better clinical hygiene.",
     {2: (3, "Healthcare applications employ gesture recognition")}, "medium", "background"),
    ("q38", "Why would gesture control be useful for astronauts?",
     "Conventional input devices may be difficult to operate under constrained conditions.",
     {2: (3, "astronaut-assistance systems")}, "easy", "background"),
    ("q39", "Is there evidence that ResNet-50 did not overfit?",
     "Yes: the gap between training and validation accuracy is small and the loss curves do not diverge.",
     {17: (3, "suggests minimal overfitting"), 18: (2, "absence of significant divergence")}, "hard", "results"),
    ("q40", "Which model learned more slowly, and what might fix that?",
     "Swin Transformer converged slightly more slowly; it may need larger datasets or longer training.",
     {20: (3, "convergence rate appears slightly slower")}, "hard", "results"),
    ("q41", "How is recall calculated from true positives and false negatives?", "Recall = TP / (TP + FN).",
     {15: (3, "Recall = (7) TP + FN")}, "easy", "method"),
    ("q42", "What are the downsides of the Swin Transformer?",
     "Higher compute needs, more dependence on large datasets, slightly lower performance here and more complex training.",
     {22: (3, "Greater dependence on large-scale training datasets"), 8: (2, "often require larger datasets and greater computational resources")}, "medium", "discussion"),
    ("q43", "What hardware were the experiments run on?", "An NVIDIA CUDA GPU.",
     {15: (3, "Hardware Platform NVIDIA CUDA GPU")}, "easy", "table"),
    ("q44", "Who introduced image recognition with transformers, according to the related-work table?", "Dosovitskiy et al. (2021).",
     {8: (3, "Dosovitskiy"), 24: (2, "Dosovitskiy")}, "medium", "table"),
    ("q45", "Which journal published the 3DCNN and LSTM paper?", "IEEE Access (2019).",
     {25: (3, "FSM Context-Aware Model. IEEE Access")}, "hard", "references"),
]

# Not in the document at all.
OUT_OF_SCOPE = [
    ("x01", "What is the capital of Australia?"),
    ("x02", "How many days do I have to return a product for a refund?"),
    ("x03", "How do I install Docker on Windows?"),
    ("x04", "Who won the 2022 football World Cup?"),
    ("x05", "What is the notice period in my employment contract?"),
]
# Related to the topic, but the paper does not give the answer. Page 24 says latency and memory
# were not assessed; the others are never mentioned.
INSUFFICIENT = [
    ("i01", "What was the inference latency of ResNet-50 in milliseconds?"),
    ("i02", "How many hours did it take to train the Swin Transformer?"),
    ("i03", "What weight decay value was used?"),
    ("i04", "What was the F1-score for the palm gesture alone?"),
    ("i05", "How many different people appear in the HaGRID images?"),
]


def main() -> None:
    sys.stdout.reconfigure(encoding="utf-8")
    con = sqlite3.connect(f"file:{DB.as_posix()}?mode=ro", uri=True)
    doc_id = con.execute("select id from documents where original_filename=?", (FILENAME,)).fetchone()[0]
    pages = {n: norm(t) for n, t in con.execute(
        "select page_number, clean_text from document_pages where document_id=?", (doc_id,))}
    bad = 0
    out, evidence = [], {}
    for qid, question, answer, ev, diff, cat in Q:
        for p, (_, quote) in ev.items():
            if norm(quote) not in pages[p]:
                bad += 1
                print(f"MISSING  {qid} page {p}: {quote!r}")
            extra = [n for n, t in pages.items() if norm(quote) in t and n not in ev]
            if extra:
                print(f"REVIEW   {qid}: {quote!r} is also on unlabelled page(s) {extra}")
        out.append({
            "external_id": qid, "question": question, "expected_answer": answer,
            "relevant": [{"document_id": doc_id, "pages": sorted(ev),
                          "page_grades": {str(p): g for p, (g, _) in sorted(ev.items())}}],
            "difficulty": diff, "question_type": "answerable", "category": cat})
        evidence[qid] = {str(p): {"grade": g, "quote": q} for p, (g, q) in sorted(ev.items())}
    for rows, kind in ((OUT_OF_SCOPE, "out_of_scope"), (INSUFFICIENT, "insufficient_evidence")):
        out += [{"external_id": i, "question": q, "question_type": kind} for i, q in rows]
    print(f"{len(Q)} answerable, {len(OUT_OF_SCOPE)} out of scope, {len(INSUFFICIENT)} insufficient; "
          f"{sum(len(q[3]) for q in Q)} page labels, {bad} bad quotes")
    if bad:
        raise SystemExit(1)
    (HERE / "questions.json").write_text(
        json.dumps({"questions": out}, indent=2, ensure_ascii=False), encoding="utf-8")
    (HERE / "evidence.json").write_text(
        json.dumps(evidence, indent=2, ensure_ascii=False), encoding="utf-8")


if __name__ == "__main__":
    main()
