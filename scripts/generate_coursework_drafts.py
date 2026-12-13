"""Populate the university proposal and thesis templates with project evidence.

The source templates remain unchanged. Generated Word files are working drafts:
unknown personal details and scientifically incomplete result sections are marked
explicitly instead of being invented.
"""

import json
from pathlib import Path

from docx import Document
from docx.enum.text import WD_ALIGN_PARAGRAPH
from docx.shared import Inches, Pt

from generate_thesis_figures import generate_figures


ROOT = Path(__file__).resolve().parents[1]
COURSEWORK = ROOT / "documents" / "coursework"
TEMPLATES = COURSEWORK / "templates"
DRAFTS = COURSEWORK / "drafts"
PARTICULARS_PATH = COURSEWORK / "project_particulars.json"

if not PARTICULARS_PATH.is_file():
    raise FileNotFoundError(
        f"Missing local coursework metadata: {PARTICULARS_PATH}. "
        "Copy project_particulars.example.json and fill it before generating drafts."
    )
PARTICULARS = json.loads(PARTICULARS_PATH.read_text(encoding="utf-8"))


def particular(name: str) -> str:
    value = PARTICULARS.get(name)
    if not isinstance(value, str) or not value.strip():
        raise ValueError(f"Missing coursework particular: {name}")
    return value.strip()

TITLE = (
    "Robust and Computationally Efficient Retinal Blood Vessel Segmentation "
    "Using Deep Learning Under Variable Fundus Image Quality"
)
CANDIDATE = particular("candidate")
REGISTRATION = particular("registration")
UNIVERSITY = particular("university")
SCHOOL = particular("school")
DEPARTMENT = particular("department")
PROGRAMME = particular("programme")
COURSE = particular("course")
SUPERVISOR = particular("supervisor")
SUPERVISOR_TITLE = particular("supervisor_title")
ACADEMIC_YEAR = particular("academic_year")
PROPOSAL_SUBMISSION_DATE = particular("proposal_submission_date")
THESIS_SUBMISSION_DATE = particular("thesis_submission_date")
THESIS_SUBMISSION_MONTH_YEAR = particular("thesis_submission_month_year")
ORAL_DEFENCE_DATE = particular("oral_defence_date")
DEDICATION = particular("dedication")
ACKNOWLEDGEMENTS = particular("acknowledgements")


ABSTRACT_PROPOSAL = """
Retinal vessel segmentation converts a fundus photograph into a pixel-level map
of the vascular network. Although deep convolutional models can achieve strong
overlap scores, their reported performance may conceal broken connectivity,
missed thin vessels, sensitivity to image degradation and high computational
cost. This study proposes an auditable comparison of a standard U-Net, a
depthwise-separable lightweight U-Net and the same lightweight architecture
trained with controlled image-quality degradations. The original FIVES dataset
will be integrity-audited and divided using a frozen, disease- and
quality-stratified development split while its official 200-image test partition
remains sealed until model decisions are fixed. Models will be trained from
native-resolution patches and evaluated through overlapping tiled inference.
Primary and secondary outcomes will include Dice, intersection-over-union,
sensitivity, specificity, precision, centerline Dice, thin-centerline recall,
connectivity, parameter count, latency and peak accelerator allocation. Three
predeclared training seeds and image-level bootstrap confidence intervals will
characterise variability. The frozen configuration will then be evaluated once
on the official FIVES test set and without fine-tuning on HRF and CHASE_DB1.
Expected outputs are defensible evidence about the accuracy–robustness–efficiency
trade-off, a reproducible experiment ledger and a research-only web application
for displaying masks and overlays. The study does not diagnose eye disease and
will not claim clinical validity.
"""

ABSTRACT_THESIS = """
Retinal vessel segmentation converts colour fundus photographs into pixel-level
maps of the vascular network, but overlap scores alone can conceal broken
connectivity, missed thin vessels, sensitivity to image degradation and high
computational cost. This study developed and evaluated a reproducible standard
U-Net, a depthwise-separable lightweight U-Net, and the same lightweight
architecture trained with controlled image-quality degradations. The original
FIVES dataset was integrity-audited; seven official-training records were
excluded under a pre-model policy, leaving a frozen 504-image training and
89-image validation split. Models used native-resolution patches and
overlapping tiled inference. Three predeclared seeds were assessed using Dice,
IoU, sensitivity, specificity, precision, clDice, thin-centreline recall,
connectivity, parameter count, latency and accelerator memory. After the
configuration and analysis policy were frozen, all nine checkpoints were
evaluated once on the 200-image official FIVES test partition, producing 1,800
image-level records. The robust lightweight configuration achieved an
across-seed test Dice of 0.8110 ± 0.0039, clDice of 0.8194 ± 0.0057 and
thin-centreline recall of 0.3241 ± 0.0014. The corresponding Dice values were
0.7828 ± 0.0149 for the clean lightweight model and 0.7677 ± 0.0177 for
standard U-Net. The robust lightweight model used 236,156 parameters, 87.98%
fewer than standard U-Net, and reduced mean Tesla T4 inference latency by
46.68%, although it did not reduce measured peak accelerator allocation.
Performance was lowest in the glaucoma group, demonstrating subgroup variation
despite the stable overall configuration ranking. The results show that compact
architecture and quality-aware training can jointly improve segmentation,
topology, thin-vessel preservation and latency under the frozen within-FIVES
protocol. Without external fine-tuning, robust lightweight U-Net achieved Dice
0.7498 on HRF and 0.7168 on CHASE_DB1, compared with 0.7380 and 0.7233 for
standard U-Net. It led HRF Dice and CHASE_DB1 clDice, sensitivity and
thin-centreline recall, but not CHASE_DB1 Dice. External Dice was lower than
official FIVES performance for every configuration, confirming domain shift
and showing that the larger within-FIVES robust-training advantage did not
transfer at the same magnitude. The accompanying application is a
research-only visualisation prototype and not a diagnostic system.
"""

BACKGROUND = """
The retinal vascular tree is visible non-invasively in colour fundus
photographs. Segmenting that tree creates a binary representation that can
support research on vascular morphology, image registration and quantitative
retinal analysis. Earlier automated methods used matched filters, ridge
detectors, vessel tracking and supervised classifiers. Benchmark datasets such
as STARE and DRIVE made comparison possible, but their relatively small image
counts, differing fields of view and observer-dependent labels also exposed the
difficulty of comparing methods across datasets (Hoover et al., 2000; Staal et
al., 2004). CHASE_DB1 later contributed images from both eyes of 14 children,
while HRF provided 45 high-resolution images with vessel and field-of-view
annotations (Fraz et al., 2012; Budai et al., 2013).

Deep convolutional neural networks shifted medical image segmentation from
hand-engineered features toward learned hierarchical representations (Litjens
et al., 2017). U-Net became a widely used encoder–decoder architecture because
skip connections combine contextual features with spatial detail and its
original training strategy was designed for limited biomedical data
(Ronneberger et al., 2015). However, architecture alone does not guarantee a
reliable experiment. Dataset properties, preprocessing, loss functions,
thresholding and evaluation design can affect performance as much as network
novelty, a point reinforced by nnU-Net and reproducibility research (Isensee et
al., 2021; Bosma et al., 2024).

Retinal vessel segmentation presents three linked challenges. First, vessel
pixels occupy much less area than background, so overall accuracy can be high
even when small vessels are missed. Dice-based losses help manage imbalance,
but an overlap score can give similar values to networks with different vessel
connectivity (Sudre et al., 2017; Shit et al., 2021). Second, illumination,
blur, contrast, sensor noise and pathology change vessel visibility. A model
trained on one image source may therefore lose sensitivity on another source.
Third, increasingly complex models can raise parameter, storage and inference
requirements without providing a proportionate improvement. Depthwise
separable convolution offers one route to reducing computation by separating
spatial filtering from channel mixing (Howard et al., 2017).

FIVES is especially relevant because it contains 800 manually labelled
2048-by-2048 fundus images distributed across normal, diabetic retinopathy,
glaucoma and age-related macular degeneration groups, together with image
quality information and an official 600/200 train/test organisation (Jin et
al., 2022). Its larger scale supports a more rigorous controlled comparison,
but public patient identifiers are not available for enforcing a
participant-disjoint development split. This study therefore treats data audit,
duplicate detection, explicit exclusions, immutable split records and cautious
claims as part of the method rather than administrative details.

The Kenyan context motivates reproducible and computationally economical
research systems, but this project does not assume that a small model is
clinically deployable merely because it is fast. Instead, it evaluates whether
a compact architecture can retain vessel overlap, thin-vessel sensitivity and
network continuity under matched conditions. The intended contribution is a
transparent accuracy–robustness–efficiency benchmark, externally tested on
public datasets, plus a research visualisation prototype with an explicit
non-diagnostic boundary.
"""

PROBLEM = """
Published retinal vessel segmentation scores are often reported on small
datasets or a single training run and are difficult to compare when image
resizing, field-of-view masks, thresholds and preprocessing differ. A high Dice
or pixel-accuracy value may also conceal clinically relevant structural errors:
thin branches can disappear, vessel segments can break, and background pixels
can dominate specificity. Shit et al. (2021) demonstrated why overlap and
topology must be considered together for tubular networks. Cross-dataset work
also shows that models performing well on their training domain may deteriorate
when applied to images acquired under different conditions.

At the same time, pursuing increasingly complicated networks can obscure
whether comparable performance is achievable with far fewer parameters. Fu et
al. (2021) found that carefully trained few-parameter U-Net variants can remain
competitive, while lightweight retinal networks continue to investigate the
same efficiency question. Yet model size alone is insufficient: robustness to
quality variation, seed-to-seed variability, native-resolution latency and
external generalisation must be evaluated under one controlled protocol.

The specific problem addressed by this study is therefore the lack of an
auditable, matched comparison that jointly measures segmentation overlap,
thin-vessel preservation, connectivity, degradation robustness and
computational cost for standard and lightweight U-Net variants on FIVES. If
this gap is not addressed, marginal validation improvements may be mistaken for
stable gains, compact models may be promoted without adequate structural
evaluation, and a prototype may appear more mature than its evidence permits.
"""

PURPOSE = """
The purpose of this study is to design and rigorously evaluate a reproducible,
resource-efficient retinal vessel segmentation pipeline, determining whether a
depthwise-separable U-Net with quality-aware training can preserve accuracy,
thin-vessel sensitivity and vascular continuity under variable fundus image
quality while reducing model size and inference latency.
"""

GENERAL_OBJECTIVE = """
To develop and evaluate a robust, computationally efficient deep-learning
pipeline for retinal blood vessel segmentation under variable fundus image
quality using public datasets and a reproducible experimental protocol.
"""

OBJECTIVES = [
    "To audit, document and quality-control the FIVES image and vessel-mask archive and freeze a defensible development split.",
    "To establish a native-resolution standard U-Net baseline and compare it with a matched depthwise-separable lightweight U-Net.",
    "To measure the effect of quality-degradation training on overlap, thin-vessel recall, connectivity, latency and parameter requirements across three predeclared seeds.",
    "To evaluate the frozen configuration once on the official FIVES test partition and without fine-tuning on HRF and CHASE_DB1, and to demonstrate it in a research-only web application.",
]

QUESTIONS = [
    "RQ1: How much does the lightweight U-Net reduce model size and inference latency, and what is its effect on native-resolution segmentation quality?",
    "RQ2: Does controlled quality-degradation training improve robustness to blur, illumination variation, contrast reduction and noise?",
    "RQ3: How do the configurations differ in thin-vessel preservation and connectivity, and how well does the frozen configuration generalise without fine-tuning to HRF and CHASE_DB1?",
]

HYPOTHESES = """
H1: The lightweight U-Net will materially reduce trainable parameters and
inference latency relative to the standard U-Net while retaining comparable or
better Dice. H2: Quality-degradation training will improve robustness relative
to the same lightweight architecture trained without those degradations. H3:
models with similar overlap scores will exhibit measurable differences in
clDice and thin-centerline recall. H4: evaluation on HRF and CHASE_DB1 will
produce a domain-related performance change relative to FIVES.
"""

SIGNIFICANCE = """
The study contributes an evidence-centred comparison rather than presenting
another architecture solely on the basis of a headline score. For knowledge,
it reports how model compactness and quality-aware training relate to overlap,
thin-vessel detection and topology under matched conditions and multiple random
seeds. For practice, it provides a reproducible pipeline that records dataset,
split, checkpoint, environment and result identities, enabling later audit or
replication. For resource-constrained research groups, parameter count and
native-resolution latency clarify what is gained or lost when replacing a
standard U-Net with a compact model. The external HRF and CHASE_DB1 stage tests
whether conclusions survive a change of dataset rather than only a held-out
split from the same source. The accompanying FastAPI and Next.js application
demonstrates a clean separation between model inference and user interaction.
Its value is educational and investigative: it displays vessel masks and
overlays but is deliberately labelled research-only and does not provide
diagnosis, triage or treatment advice.
"""

SCOPE = """
The study covers binary retinal vessel segmentation in publicly released colour
fundus photographs. FIVES is the primary dataset; HRF and CHASE_DB1 are reserved
for external evaluation without model fine-tuning. The experimental factors are
architecture, training-time quality degradation, training seed, evaluation
quality condition and dataset. Outcomes include Dice, IoU, sensitivity,
specificity, precision, clDice, thin-centerline recall, skeleton-component
ratio, parameters, checkpoint size, latency and peak allocated accelerator
memory. The work uses full-resolution tiled inference and a fixed threshold of
0.5. It does not classify eye diseases, estimate clinical risk, collect new
patient data, optimise treatment, or claim deployment readiness. Synthetic
degradations are controlled stress tests and are not treated as a complete model
of real camera or clinical acquisition failures.
"""

LIMITATIONS = """
FIVES does not expose public participant identifiers that permit a verified
patient-disjoint development split, so image-level separation cannot rule out
participant leakage. The FIVES field of view is estimated from image intensity
rather than supplied as an official mask. Synthetic blur, brightness, contrast
and noise do not represent every real acquisition defect. Ground-truth vessel
annotations are observer-dependent, especially for small vessels. Three seeds
characterise some training variability but do not support strong distributional
claims about random initialisation. GPU latency is hardware- and software-
specific. These limitations are mitigated through duplicate audit, explicit
exclusions, a frozen split and threshold, hash-addressed artifacts, per-image
metrics, bootstrap intervals, across-seed summaries, external evaluation and
conservative interpretation.
"""

KEY_TERMS = """
Retinal vessel segmentation is the pixel-level classification of fundus-image
pixels as vessel or background. A fundus image is a colour photograph of the
interior surface of the eye. U-Net is an encoder–decoder segmentation network
with skip connections. A lightweight U-Net replaces standard convolutions with
depthwise-separable operations to reduce parameters. Dice measures overlap
between predicted and reference vessel masks. clDice measures agreement between
mask regions and their skeletonised centre lines. Thin-centerline recall is the
fraction of ground-truth skeleton pixels with local radius at most two pixels
detected within a one-pixel tolerance. Domain shift is a change in image
distribution between development and external datasets.
"""

THEORY = """
This computational study is underpinned by statistical learning and semantic
segmentation rather than a behavioural theory. Statistical learning frames a
model as a function estimated from finite labelled examples. Its development
performance contains both systematic effects of the architecture and training
procedure and stochastic effects of sampling and optimisation. This motivates
matched comparisons, frozen validation decisions and multiple training seeds;
a single favourable run cannot reliably establish that one procedure is better
(Bosma et al., 2024).

The U-Net encoder–decoder framework supplies the architectural foundation.
Successive encoder stages build contextual representations, decoder stages
restore spatial resolution, and skip connections recover localisation detail
(Ronneberger et al., 2015). Depthwise-separable convolution provides the
efficiency mechanism: spatial filtering is performed independently within each
channel before a pointwise convolution mixes channels, reducing weights and
multiply operations relative to a dense convolution (Howard et al., 2017).

The third element is topology-aware evaluation. Dice is a regional overlap
measure and does not directly encode whether a vascular tree remains connected.
clDice compares predicted and reference skeletons with the opposing masks and
therefore emphasises centreline precision and sensitivity (Shit et al., 2021).
This study combines Dice, clDice, a predeclared thin-centreline measure and a
component ratio rather than treating any single metric as complete.

Finally, domain-shift theory predicts that performance estimated under one
acquisition distribution may not transfer to another. Camera properties,
resolution, population, disease mix and annotation policy differ among FIVES,
HRF and CHASE_DB1. External evaluation without fine-tuning is therefore used to
characterise generalisation, not to select or repair the model after the FIVES
test has been opened.
"""

CONCEPTUAL = """
The independent variables are model configuration (standard U-Net, clean
lightweight U-Net or degradation-trained lightweight U-Net), training seed and
image-quality condition. The dependent variables are segmentation overlap,
pixel sensitivity/precision, centreline topology, thin-vessel recall and
computational efficiency. Dataset and disease group may moderate performance.
Training budget, development split, loss, patch size, threshold, tile overlap
and evaluation code are controlled. Conceptually: architecture and training
quality policy → learned vessel representation → overlap/topology/efficiency
outcomes, with image quality and dataset domain influencing the observed
performance.
"""

EMPIRICAL_1 = """
Traditional retinal vessel work established both the task and its evaluation
problems. Hoover et al. (2000) combined matched-filter responses with local and
global vessel features on STARE, while Staal et al. (2004) used ridge features
and supervised classification in work associated with DRIVE. Fraz et al.
(2012) introduced an ensemble classification approach and CHASE_DB1, and Budai
et al. (2013) evaluated robust vessel segmentation on the high-resolution HRF
database. These studies demonstrate long-standing concern with low contrast,
varying vessel width and observer ground truth. They also show why results from
different fields of view, resolutions and annotation policies should not be
compared as if the protocols were identical. FIVES expanded the available
evidence with 800 labelled high-resolution photographs across four diagnostic
groups and quality criteria (Jin et al., 2022), making it suitable for a
controlled development/test study after integrity audit.
"""

EMPIRICAL_2 = """
U-Net remains an influential baseline in biomedical segmentation because its
skip-connected encoder–decoder structure combines localisation and context
(Ronneberger et al., 2015). Isensee et al. (2021) showed through nnU-Net that
careful configuration can outperform specialised architectures across many
tasks, cautioning against attributing progress to architecture alone. Fu et al.
(2021) directly examined few-parameter U-Nets for retinal vessels and found that
substantial simplification can retain competitive performance and sometimes
improve cross-dataset behaviour. Islam et al. (2023) similarly proposed a
lightweight vessel segmentor for constrained devices. These findings justify a
matched lightweight comparison, but they do not establish that every compact
network is robust. The present study therefore holds the split, loss, training
budget and inference policy constant and measures parameter count and latency
alongside accuracy.
"""

EMPIRICAL_3 = """
Image quality and vascular structure require evaluation beyond aggregate pixel
accuracy. The FIVES descriptor includes illumination/colour, blur and contrast
criteria, while reviews of retinal vessel segmentation identify low contrast,
thin structures and acquisition variability as persistent challenges (Jin et
al., 2022; Sule, 2022). Quality-aware augmentation can expose a model to
controlled variability, but stress-test results should not be misrepresented as
performance on naturally degraded clinical images. For topology, Shit et al.
(2021) proposed clDice to distinguish tubular predictions that have similar
regional overlap but different connectedness. For imbalance, Dice-based losses
give vessel pixels greater influence than raw pixel accuracy (Sudre et al.,
2017). This study integrates these ideas through training-only degradations,
clean and degraded validation conditions, clDice, thin-centreline recall and
component analysis. It also follows reproducibility evidence by reporting three
predeclared seeds rather than selecting the best seed after evaluation (Bosma et
al., 2024).
"""

CRITIQUE = """
Existing studies frequently optimise for a benchmark score while varying
preprocessing, resolution, field-of-view policy and threshold, which weakens
direct comparison. Some report only one seed or the best run, omit parameter or
latency measurements, and use accuracy despite severe class imbalance. Many
compact-model papers train and test within each dataset, leaving transfer to an
unseen domain uncertain. Conversely, topology-aware methods can improve
connectivity but add training complexity and are not always evaluated against a
matched pixel-loss baseline. The present design addresses these weaknesses with
an audited dataset, fixed protocol, matched architectures, three seeds,
structural metrics, hardware-specific efficiency reporting and an external
no-fine-tuning stage. It does not claim that these research questions are new;
the contribution is the auditable combination of them on FIVES.
"""

GAPS = """
The study addresses four connected gaps: limited evidence about the stability
of lightweight-versus-standard U-Net conclusions across training seeds; limited
joint reporting of overlap, thin-vessel and connectivity outcomes under quality
degradation; insufficiently matched reporting of parameter count and
native-resolution latency; and uncertainty about whether a FIVES-developed
configuration transfers unchanged to HRF and CHASE_DB1. The research prototype
also provides a reproducible route from a hash-verified checkpoint to a bounded
inference service without presenting the output as clinical advice.
"""

METHODOLOGY = {
    "3.1 Introduction": "This chapter describes the quantitative computational experiment used to audit public data, train matched segmentation models, freeze model decisions and evaluate accuracy, robustness, topology, efficiency and external generalisation.",
    "3.2 Research Philosophy": "The study adopts a positivist orientation: predefined configurations are evaluated through observable and repeatable numerical measurements. Interpretation remains cautious because labels, field-of-view estimation and dataset sampling introduce measurement uncertainty.",
    "3.3 Research Design": "A controlled comparative experimental design is used. Three configurations are trained under the same development split, patch size, loss, optimiser, epoch ceiling and early-stopping rule. The architecture and training-degradation policy are the principal manipulated factors. Model selection uses only frozen development validation; the official FIVES test is opened once after the configuration and analysis policy are frozen. HRF and CHASE_DB1 are then evaluated without fine-tuning.",
    "3.4 Target Population": "The target population is colour fundus photography for which retinal vessel masks are required for research analysis. The accessible primary population is the original FIVES release: 800 labelled 2048×2048 images, organised as 600 official training and 200 official test images across four disease groups. HRF contains 45 high-resolution images and CHASE_DB1 contains 28 images from 14 children for external evaluation.",
    "3.5 Sampling Design": "A census of the available FIVES release is audited. Seven unusable or policy-excluded training records are removed before development splitting. The remaining eligible official-training images are divided into 504 training and 89 validation images using a fixed seed and coarse disease/quality strata. The official 200-image test partition is not sampled or inspected during development. No sample-size formula is used because the study evaluates the full accessible benchmark datasets.",
    "3.6 Data Collection": "Data are secondary, publicly released fundus images, vessel masks and quality metadata. Automated instruments include the checksum downloader, pairing and duplicate audit, quality-workbook parser, immutable JSON split manifest, training and evaluation commands, checkpoint manifests and provenance verifier. Collection consists of acquiring the original archive, verifying its published checksum, extracting it, validating image–mask pairs, reviewing anomalies, freezing exclusions and preserving dataset and artifact hashes.",
    "3.7 Validity and Reliability": "Construct validity is strengthened by using complementary overlap, pixel, centreline, thin-vessel and connectivity measures. Internal validity is supported through matched training budgets and a frozen validation-only selection policy. Reliability is supported by seeds 7, 42 and 123, deterministic split and degradation seeds, exact checkpoint hashes, environment records, image-level bootstrap intervals and automated tests. External validity is assessed on HRF and CHASE_DB1, while differences in cameras, populations, annotations and FOV policy are reported rather than hidden.",
    "3.8 Data Analysis and Presentation": "Python, PyTorch, NumPy, SciPy, scikit-image and pandas are used. For every image, confusion counts produce Dice, IoU, sensitivity, specificity and precision within the FOV. Skeletonisation produces clDice, thin-centreline recall and a skeleton-component ratio. Results are summarised by configuration and seed using means, medians, sample standard deviations and 2,000 image-level bootstrap repetitions with seed 2026. Parameters, checkpoint bytes, latency and peak allocated accelerator memory describe efficiency. Tables, confidence intervals and representative overlays present findings without selecting a seed from test performance.",
    "3.9 Ethical Considerations": "The project uses public secondary datasets and does not recruit participants, collect identifiers or make clinical decisions. Dataset licences, attribution and provider terms will be observed. Images and outputs will be used only for research and education; the application carries a non-diagnostic warning and should not receive private clinical uploads. Institutional guidance will determine whether formal ethics review or exemption documentation is required. Data handling will follow applicable university policy and the Kenya Data Protection Act, 2019. Claims will acknowledge the absence of public FIVES patient identifiers and will not assert participant-independent performance.",
}

REFERENCES = [
    "Bosma, J. S., Peeters, D., Alves, N., Saha, A., Saghir, Z., Jacobs, C., & Huisman, H. (2024). Reproducibility of training deep learning models for medical image analysis. Proceedings of Machine Learning Research, 227, 1269–1287.",
    "Budai, A., Bock, R., Maier, A., Hornegger, J., & Michelson, G. (2013). Robust vessel segmentation in fundus images. International Journal of Biomedical Imaging, 2013, 154860. https://doi.org/10.1155/2013/154860",
    "Fraz, M. M., Remagnino, P., Hoppe, A., Uyyanonvara, B., Rudnicka, A. R., Owen, C. G., & Barman, S. A. (2012). An ensemble classification-based approach applied to retinal blood vessel segmentation. IEEE Transactions on Biomedical Engineering, 59(9), 2538–2548. https://doi.org/10.1109/TBME.2012.2205687",
    "Fu, W., Breininger, K., Schaffert, R., Pan, Z., & Maier, A. (2021). ‘Keep it simple, scholar’: An experimental analysis of few-parameter segmentation networks for retinal vessels in fundus imaging. International Journal of Computer Assisted Radiology and Surgery, 16, 849–858. https://doi.org/10.1007/s11548-021-02340-1",
    "Galdran, A., Anjos, A., Dolz, J., Chakor, H., Lombaert, H., & Ben Ayed, I. (2022). State-of-the-art retinal vessel segmentation with minimalistic models. Scientific Reports, 12, 6174. https://doi.org/10.1038/s41598-022-09675-y",
    "Hoover, A., Kouznetsova, V., & Goldbaum, M. (2000). Locating blood vessels in retinal images by piecewise threshold probing of a matched filter response. IEEE Transactions on Medical Imaging, 19(3), 203–210. https://doi.org/10.1109/42.845178",
    "Howard, A. G., Zhu, M., Chen, B., Kalenichenko, D., Wang, W., Weyand, T., Andreetto, M., & Adam, H. (2017). MobileNets: Efficient convolutional neural networks for mobile vision applications. arXiv. https://doi.org/10.48550/arXiv.1704.04861",
    "Islam, M. T., Khan, H. A., Naveed, K., & Nauman, A. (2023). LUVS-Net: A lightweight U-Net vessel segmentor for retinal vasculature detection in fundus images. Electronics, 12(8), 1786. https://doi.org/10.3390/electronics12081786",
    "Isensee, F., Jaeger, P. F., Kohl, S. A. A., Petersen, J., & Maier-Hein, K. H. (2021). nnU-Net: A self-configuring method for deep learning-based biomedical image segmentation. Nature Methods, 18, 203–211. https://doi.org/10.1038/s41592-020-01008-z",
    "Jin, K., Huang, X., Zhou, J., Li, Y., Yan, Y., Sun, Y., Zhang, Q., Wang, Y., & Ye, J. (2022). FIVES: A fundus image dataset for artificial intelligence based vessel segmentation. Scientific Data, 9, 475. https://doi.org/10.1038/s41597-022-01564-3",
    "Kovács, G., & Fazekas, A. (2022). A new baseline for retinal vessel segmentation: Numerical identification and correction of methodological inconsistencies affecting 100+ papers. Medical Image Analysis, 75, 102300. https://doi.org/10.1016/j.media.2021.102300",
    "Litjens, G., Kooi, T., Bejnordi, B. E., Setio, A. A. A., Ciompi, F., Ghafoorian, M., van der Laak, J. A. W. M., van Ginneken, B., & Sánchez, C. I. (2017). A survey on deep learning in medical image analysis. Medical Image Analysis, 42, 60–88. https://doi.org/10.1016/j.media.2017.07.005",
    "Renard, F., Guedria, S., De Palma, N., & Vuillerme, N. (2020). Variability and reproducibility in deep learning for medical image segmentation. Scientific Reports, 10, 13724. https://doi.org/10.1038/s41598-020-69920-0",
    "Ronneberger, O., Fischer, P., & Brox, T. (2015). U-Net: Convolutional networks for biomedical image segmentation. In Medical Image Computing and Computer-Assisted Intervention (pp. 234–241). Springer. https://doi.org/10.1007/978-3-319-24574-4_28",
    "Shit, S., Paetzold, J. C., Sekuboyina, A., Ezhov, I., Unger, A., Zhylka, A., Pluim, J. P. W., Bauer, U., & Menze, B. H. (2021). clDice—A novel topology-preserving loss function for tubular structure segmentation. Proceedings of the IEEE/CVF Conference on Computer Vision and Pattern Recognition, 16560–16569. https://doi.org/10.1109/CVPR46437.2021.01629",
    "Staal, J., Abràmoff, M. D., Niemeijer, M., Viergever, M. A., & van Ginneken, B. (2004). Ridge-based vessel segmentation in color images of the retina. IEEE Transactions on Medical Imaging, 23(4), 501–509. https://doi.org/10.1109/TMI.2004.825627",
    "Su, Y., Cheng, J., Cao, G., & Liu, H. (2022). How to design a deep neural network for retinal vessel segmentation: An empirical study. Biomedical Signal Processing and Control, 77, 103761. https://doi.org/10.1016/j.bspc.2022.103761",
    "Sudre, C. H., Li, W., Vercauteren, T., Ourselin, S., & Cardoso, M. J. (2017). Generalised Dice overlap as a deep learning loss function for highly unbalanced segmentations. In Deep Learning in Medical Image Analysis and Multimodal Learning for Clinical Decision Support (pp. 240–248). Springer. https://doi.org/10.1007/978-3-319-67558-9_28",
    "Sule, O. O. (2022). A survey of deep learning for retinal blood vessel segmentation methods: Taxonomy, trends, challenges and future directions. IEEE Access, 10, 38202–38236. https://doi.org/10.1109/ACCESS.2022.3163247",
    "Zhang, Y., He, M., Chen, Z., Hu, K., Li, X., & Gao, X. (2024). LiViT-Net: A U-Net-like, lightweight Transformer network for retinal vessel segmentation. Computational and Structural Biotechnology Journal, 24, 213–224. https://doi.org/10.1016/j.csbj.2024.03.003",
]

DEVELOPMENT_RESULTS = """
The completed development stage comprised the standard U-Net, clean lightweight
U-Net and degradation-trained lightweight U-Net under seeds 7, 42 and 123. On
the frozen 89-image validation partition, the across-seed mean Dice values were
0.8124 ± 0.0147, 0.8235 ± 0.0069 and 0.8466 ± 0.0023 respectively. The
corresponding clDice values were 0.8199 ± 0.0173, 0.8337 ± 0.0094 and 0.8572 ±
0.0040; thin-centreline recall was 0.2021 ± 0.0212, 0.2579 ± 0.0513 and 0.3546
± 0.0073. The robust lightweight configuration led the three metrics in every
seed and had positive robust-minus-clean effects for all eight predefined
degradation conditions. It used 236,156 parameters compared with 1,964,097 for
the standard U-Net, an 87.98% reduction, and its mean T4 latency was 45.95%
lower. Measured peak accelerator allocation was higher for the lightweight
models, so no GPU-memory advantage is claimed. These are development-validation
results, not official-test or external-validation findings.
"""

OFFICIAL_RESULTS = """
The one-time V6 evaluation completed all nine frozen checkpoints on the 200
official FIVES test images, producing 1,800 image-level records. Across seeds,
standard U-Net achieved Dice 0.7677 ± 0.0177, clDice 0.7733 ± 0.0220 and
thin-centreline recall 0.1950 ± 0.0294. Clean lightweight U-Net achieved Dice
0.7828 ± 0.0149, clDice 0.7917 ± 0.0162 and thin-centreline recall 0.2518
± 0.0484. Robust lightweight U-Net led with Dice 0.8110 ± 0.0039, clDice
0.8194 ± 0.0057 and thin-centreline recall 0.3241 ± 0.0014. Its image-level
95% bootstrap interval for mean Dice was 0.7899–0.8304. Relative to standard
U-Net, it improved Dice by 0.0433, clDice by 0.0461 and thin-centreline recall
by 0.1290; relative to clean lightweight U-Net, the improvements were 0.0282,
0.0276 and 0.0723 respectively. The frozen configuration decision therefore
remained unchanged, and no individual seed was selected from test performance.
"""

OFFICIAL_RESULTS_TABLE = """
Configuration | Parameters | Dice mean ± seed SD | Dice 95% image-bootstrap CI | clDice mean ± seed SD | Thin recall mean ± seed SD
Standard U-Net | 1,964,097 | 0.7677 ± 0.0177 | 0.7439–0.7897 | 0.7733 ± 0.0220 | 0.1950 ± 0.0294
Clean lightweight U-Net | 236,156 | 0.7828 ± 0.0149 | 0.7599–0.8042 | 0.7917 ± 0.0162 | 0.2518 ± 0.0484
Robust lightweight U-Net | 236,156 | 0.8110 ± 0.0039 | 0.7899–0.8304 | 0.8194 ± 0.0057 | 0.3241 ± 0.0014
"""

OFFICIAL_DISEASE_RESULTS = """
Across the three robust lightweight seeds, mean Dice was 0.8539 for group A,
0.8159 for group D, 0.7262 for group G and 0.8479 for group N. Group G was the
most difficult subgroup for every configuration. Each group contained 50
official-test images. These are descriptive image-level results because public
FIVES participant identifiers are unavailable.
"""

EXTERNAL_RESULTS = """
V7 evaluated all nine frozen FIVES-trained checkpoints without fine-tuning on
45 HRF and 28 CHASE_DB1 images, producing 657 image-level model records. On
HRF, standard U-Net, clean lightweight U-Net and robust lightweight U-Net
achieved across-seed Dice of 0.7380 ± 0.0089, 0.7437 ± 0.0179 and 0.7498 ±
0.0192 respectively. The robust model led HRF Dice, while clean lightweight
U-Net led HRF clDice (0.7982), sensitivity (0.8795) and thin-centreline recall
(0.5011). On CHASE_DB1, standard U-Net led Dice at 0.7233 ± 0.0153, followed
by robust lightweight U-Net at 0.7168 ± 0.0270 and clean lightweight U-Net at
0.7113 ± 0.0213. Robust lightweight U-Net nevertheless led CHASE_DB1 clDice
(0.7553), sensitivity (0.8329) and thin-centreline recall (0.4308).

Compared with official FIVES Dice, performance decreased on both external
datasets for every configuration. Robust lightweight U-Net decreased by 0.0612
on HRF and 0.0942 on CHASE_DB1. It retained small Dice gains over its matched
clean lightweight counterpart (0.0061 on HRF and 0.0054 on CHASE_DB1), but its
larger within-FIVES advantage did not transfer at the same magnitude. The
standard U-Net's narrow CHASE_DB1 Dice lead prevents a universal model-win
claim. Human inter-observer CHASE_DB1 Dice was 0.7769, demonstrating the
importance of identifying the annotation reference.
"""

EXTERNAL_RESULTS_TABLE = """
Dataset | Configuration | Dice mean ± seed SD | Dice 95% cluster-bootstrap CI | clDice | Sensitivity | Thin recall
HRF | Standard U-Net | 0.7380 ± 0.0089 | 0.7223–0.7540 | 0.7842 | 0.8604 | 0.4200
HRF | Clean lightweight U-Net | 0.7437 ± 0.0179 | 0.7270–0.7599 | 0.7982 | 0.8795 | 0.5011
HRF | Robust lightweight U-Net | 0.7498 ± 0.0192 | 0.7354–0.7651 | 0.7947 | 0.8744 | 0.4857
CHASE_DB1 | Standard U-Net | 0.7233 ± 0.0153 | 0.7095–0.7373 | 0.7311 | 0.7676 | 0.3338
CHASE_DB1 | Clean lightweight U-Net | 0.7113 ± 0.0213 | 0.6944–0.7266 | 0.7500 | 0.8234 | 0.4197
CHASE_DB1 | Robust lightweight U-Net | 0.7168 ± 0.0270 | 0.6995–0.7337 | 0.7553 | 0.8329 | 0.4308
"""

FINAL_CONCLUSION = """
The study concludes that a compact depthwise-separable U-Net can substantially
reduce model parameters while retaining competitive retinal-vessel
segmentation, and that controlled degradation training improved robustness,
topology and thin-vessel preservation under the matched FIVES protocol. The
robust lightweight configuration remained the frozen project choice after the
official test because it combined the strongest within-FIVES accuracy with
87.98% fewer parameters and lower latency than standard U-Net.

External evidence qualifies rather than overturns that conclusion. The robust
model led HRF Dice and led CHASE_DB1 clDice, sensitivity and thin-vessel
recall, but standard U-Net narrowly led CHASE_DB1 Dice. Every configuration
lost Dice outside FIVES, and the robust-training advantage over clean
lightweight U-Net became small. The defensible conclusion is therefore that
quality-aware lightweight training offers useful overlap, topology and
efficiency trade-offs, but does not eliminate dataset shift or guarantee
metric-wise superiority on a new population and annotation protocol. The
prototype demonstrates reproducible research inference only; these experiments
do not establish diagnostic validity, clinical effectiveness or deployment
safety.
"""


def paragraph_after(doc: Document, heading: str):
    for index, paragraph in enumerate(doc.paragraphs):
        if paragraph.text.strip() == heading:
            for candidate in doc.paragraphs[index + 1 :]:
                if candidate.text.strip():
                    return candidate
    raise KeyError(heading)


def replace_exact(doc: Document, old: str, new: str) -> None:
    matches = [paragraph for paragraph in doc.paragraphs if paragraph.text.strip() == old]
    if not matches:
        raise KeyError(old)
    matches[0].text = new.strip()


def replace_starts(doc: Document, prefix: str, new: str) -> None:
    for paragraph in doc.paragraphs:
        if paragraph.text.strip().startswith(prefix):
            paragraph.text = new.strip()
            return
    raise KeyError(prefix)


def set_after(doc: Document, heading: str, text: str) -> None:
    paragraph_after(doc, heading).text = text.strip()


def insert_figure_after(doc: Document, anchor, image: Path, caption: str):
    """Insert an embedded figure and caption after an existing paragraph."""
    picture = doc.add_paragraph()
    picture.alignment = WD_ALIGN_PARAGRAPH.CENTER
    picture.add_run().add_picture(str(image), width=Inches(6.2))
    caption_paragraph = doc.add_paragraph()
    caption_run = caption_paragraph.add_run(caption)
    caption_run.italic = True
    caption_run.font.size = Pt(10)
    caption_paragraph.alignment = WD_ALIGN_PARAGRAPH.CENTER
    anchor._p.addnext(picture._p)
    picture._p.addnext(caption_paragraph._p)
    return caption_paragraph


def set_list_items(doc: Document, start_text: str, values: list[str]) -> None:
    start = next(i for i, p in enumerate(doc.paragraphs) if p.text.strip() == start_text)
    candidates = [p for p in doc.paragraphs[start + 1 :] if p.style.name == "List Paragraph"]
    if len(candidates) < len(values):
        raise ValueError(f"Not enough list paragraphs after {start_text}")
    for paragraph, value in zip(candidates, values):
        paragraph.text = value


def replace_name_lines(doc: Document) -> None:
    lines = [p for p in doc.paragraphs if p.text.strip().startswith("Name: ___")]
    if lines:
        inline_signature = "    Signature: __________________" if "Signature:" in lines[0].text else ""
        lines[0].text = f"Name: {CANDIDATE}{inline_signature}"
    if len(lines) > 1:
        inline_signature = "    Signature: __________________" if "Signature:" in lines[1].text else ""
        lines[1].text = f"Name: {SUPERVISOR}, {SUPERVISOR_TITLE}{inline_signature}"


def format_document(doc: Document) -> None:
    normal = doc.styles["Normal"]
    normal.font.name = "Book Antiqua"
    normal.font.size = Pt(12)
    for paragraph in doc.paragraphs:
        paragraph.paragraph_format.space_after = Pt(6)
        if paragraph.style.name == "Normal":
            paragraph.alignment = WD_ALIGN_PARAGRAPH.JUSTIFY


def fill_common_chapters(doc: Document, proposal: bool) -> None:
    set_after(doc, "1.1 Background of the Study", BACKGROUND)
    set_after(doc, "1.2 Statement of the Problem", PROBLEM)
    set_after(doc, "1.3 Purpose of the Study", PURPOSE)
    replace_starts(doc, "[State the broad", GENERAL_OBJECTIVE)
    set_list_items(doc, "1.4.2 Specific Objectives", OBJECTIVES)
    set_list_items(doc, "1.5 Research Questions", QUESTIONS)
    if proposal:
        set_after(doc, "1.6 Research Hypotheses (if applicable)", HYPOTHESES)
    else:
        replace_starts(doc, "H₀:", "H₀: Under matched conditions, architecture and quality-degradation training do not produce meaningful differences in segmentation, topology, robustness or efficiency outcomes.")
        replace_starts(doc, "H₁:", "H₁: Under matched conditions, the lightweight and quality-degradation configurations produce measurable differences in segmentation, topology, robustness or efficiency outcomes.")
    set_after(doc, "1.7 Significance of the Study", SIGNIFICANCE)
    set_after(doc, "1.8 Scope and Delimitations", SCOPE)
    set_after(doc, "1.9 Limitations of the Study", LIMITATIONS)
    if proposal:
        set_after(doc, "1.10 Operational Definition of Key Terms", KEY_TERMS)
    set_after(doc, "2.1 Introduction", "This chapter reviews the foundations of retinal vessel segmentation, efficient U-Net variants, image-quality robustness, topology-aware evaluation and reproducibility, then identifies the gaps addressed by the study.")
    set_after(doc, "2.2 Theoretical Framework", THEORY)
    set_after(doc, "2.3 Conceptual Framework", CONCEPTUAL)
    replace_starts(doc, "[[Insert Conceptual Framework", "MODEL CONFIGURATION + TRAINING QUALITY POLICY → LEARNED VESSEL REPRESENTATION → OVERLAP, TOPOLOGY AND EFFICIENCY OUTCOMES\nModerators: image quality, disease group and dataset domain. Controls: split, budget, loss, threshold and tiled inference.")
    set_after(doc, "2.4 Empirical Literature Review", "The empirical review is organised around benchmark data and classical foundations, efficient deep segmentation, and robustness/topology/reproducibility.")
    replace_starts(doc, "2.4.1", "2.4.1 Retinal vessel datasets and segmentation foundations")
    replace_starts(doc, "[[Review of related studies]]", EMPIRICAL_1)
    replace_starts(doc, "2.4.2", "2.4.2 U-Net and computationally efficient segmentation")
    remaining = [p for p in doc.paragraphs if p.text.strip() == "[[Review of related studies]]"]
    if remaining:
        remaining[0].text = EMPIRICAL_2.strip()
    replace_starts(doc, "2.4.3", "2.4.3 Image quality, topology and reproducibility")
    remaining = [p for p in doc.paragraphs if p.text.strip() == "[[Review of related studies]]"]
    if remaining:
        remaining[0].text = EMPIRICAL_3.strip()
    set_after(doc, "2.5 Critique of Existing Literature", CRITIQUE)
    set_after(doc, "2.6 Research Gaps", GAPS)
    set_after(doc, "2.7 Summary of Literature Review", "The literature supports U-Net as a strong baseline, depthwise separable convolution as a compact alternative, and clDice as a complementary topology metric. It also shows that quality variation, dataset shift and random training effects can undermine a single benchmark score. The present study responds through a frozen matched comparison, three seeds, structural and efficiency outcomes, and external no-fine-tuning evaluation.")

    heading_map = {
        "3.1 Introduction": METHODOLOGY["3.1 Introduction"],
        "3.2 Research Philosophy": METHODOLOGY["3.2 Research Philosophy"],
        "3.3 Research Design": METHODOLOGY["3.3 Research Design"],
    }
    if proposal:
        heading_map.update({
            "3.4 Target Population": METHODOLOGY["3.4 Target Population"],
            "3.8 Data Analysis and Presentation": METHODOLOGY["3.8 Data Analysis and Presentation"],
            "3.9 Ethical Considerations": METHODOLOGY["3.9 Ethical Considerations"],
        })
    else:
        heading_map.update({
            "3.5 Target Population": METHODOLOGY["3.4 Target Population"],
            "3.10 Data Analysis and Presentation": METHODOLOGY["3.8 Data Analysis and Presentation"],
            "3.11 Ethical Considerations": METHODOLOGY["3.9 Ethical Considerations"],
        })
    for heading, text in heading_map.items():
        set_after(doc, heading, text)


def fill_tables(doc: Document, proposal: bool) -> None:
    terms = [
        ("Dice coefficient", "Twice the vessel intersection divided by the total predicted and reference vessel pixels within the field of view."),
        ("clDice", "A centreline-aware measure combining skeleton precision and skeleton sensitivity for tubular structures."),
        ("Lightweight U-Net", "The base-width-16 U-Net using depthwise-separable convolution, containing 236,156 trainable parameters."),
    ]
    if doc.tables:
        table = doc.tables[0]
        for row, values in zip(table.rows[1:], terms):
            row.cells[0].text, row.cells[1].text = values
    if len(doc.tables) > 1:
        rows = [
            ("1", "Architecture; parameters; latency; Dice", "Matched three-seed comparison; mean and sample SD", "Python, PyTorch, pandas"),
            ("2", "Training-quality policy; degradation condition", "Paired robustness effects and image bootstrap intervals", "Python, NumPy, SciPy"),
            ("3", "Thin-vessel and connectivity metrics; dataset domain", "clDice, thin recall, component ratio; external comparison", "scikit-image, Python"),
        ]
        for row, values in zip(doc.tables[1].rows[1:], rows):
            for cell, value in zip(row.cells, values):
                cell.text = value
    if len(doc.tables) > 2:
        hypotheses = (
            [
                ("H1", "Descriptive multi-seed comparison", "Pending final evidence", "Development evidence supportive"),
                ("H2", "Paired degradation effects", "Pending final evidence", "Development evidence supportive"),
                ("H3/H4", "Topology and external evaluation", "Pending external results", "Partially tested / H4 pending"),
            ]
            if proposal
            else [
                ("H1", "Three-seed architecture comparison", "Parameters, latency and Dice", "Descriptively supported"),
                ("H2", "Paired degradation effects", "Robust-minus-clean effects", "Descriptively supported"),
                ("H3/H4", "Topology and external evaluation", "clDice, thin recall and domain shift", "Descriptively supported"),
            ]
        )
        for row, values in zip(doc.tables[2].rows[1:], hypotheses):
            for cell, value in zip(row.cells, values):
                cell.text = value


def proposal() -> None:
    doc = Document(TEMPLATES / "SST Proposal Template - Bachelors.docx")
    replace_exact(doc, "Title: [Insert Proposed Research Title]", f"Title: {TITLE}")
    replace_exact(doc, "[Candidate Full Name]", CANDIDATE)
    replace_exact(doc, "Registration No.: [Reg. No.]", f"Registration No.: {REGISTRATION}")
    replace_starts(
        doc,
        "Programme:",
        f"Programme: {PROGRAMME}\nDepartment: {DEPARTMENT}\nCourse: {COURSE}\nAcademic Year: {ACADEMIC_YEAR}",
    )
    replace_starts(doc, "Supervisor:", f"Supervisor: {SUPERVISOR}, {SUPERVISOR_TITLE}")
    replace_starts(doc, "Date of Submission:", f"Date of Submission: {PROPOSAL_SUBMISSION_DATE}")
    replace_name_lines(doc)
    set_after(doc, "ABSTRACT", ABSTRACT_PROPOSAL)
    set_after(doc, "TABLE OF CONTENTS", "[Update this automatic table in Microsoft Word after final pagination.]")
    set_after(doc, "List of Tables", "Table 1: Operational definition of key terms\nTable 2: Objective–variable–analysis matrix")
    set_after(doc, "List of Figures", "Figure 1: Conceptual framework for robust and efficient vessel segmentation")
    set_after(doc, "List of Abbreviations and Acronyms", "API – Application Programming Interface\nCNN – Convolutional Neural Network\nFIVES – Fundus Image Vessel Segmentation dataset\nFOV – Field of View\nGPU – Graphics Processing Unit\nHRF – High-Resolution Fundus dataset\nIoU – Intersection over Union\nRQ – Research Question")
    fill_common_chapters(doc, proposal=True)
    replace_starts(doc, "[List 3–5 specific", "The following objectives are specific, measurable and aligned with the frozen experiment plan:")
    replace_starts(doc, "[Formulate research questions", "The research questions correspond directly to the specific objectives:")
    replace_starts(doc, "H₀:", "H₀: Under matched conditions, architecture and quality-degradation training do not produce meaningful differences in segmentation, topology, robustness or efficiency outcomes.")
    replace_starts(doc, "H₁:", "H₁: Under matched conditions, the lightweight and quality-degradation configurations produce measurable differences in segmentation, topology, robustness or efficiency outcomes.")
    replace_starts(doc, "[State and justify the sample size", METHODOLOGY["3.5 Sampling Design"])
    replace_starts(doc, "[Describe the sampling procedure", "Quality- and disease-stratified image-level sampling with seed 42 forms the frozen development split; the official test is retained intact. HRF and CHASE_DB1 are evaluated in full without sampling or fine-tuning.")
    replace_starts(doc, "[Describe the instruments", "The instruments are public datasets, checksum and audit scripts, a frozen JSON split, PyTorch training/evaluation modules, provenance manifests, automated tests, and the FastAPI/Next.js research prototype.")
    replace_starts(doc, "[Describe step-by-step how data will be collected", "Acquire and hash-verify each public dataset; validate image–mask pairing and integrity; review anomalies; freeze inclusion and split policy; train matched models; freeze the configuration; execute the official test once; then evaluate HRF and CHASE_DB1 without fine-tuning.")
    replace_starts(doc, "[Describe how content", "Metric definitions and the protocol are reviewed against primary literature and supervisor guidance. Complementary pixel, centreline and efficiency measures reduce reliance on a single construct.")
    replace_starts(doc, "[Describe how reliability", "Reliability is supported by three seeds, immutable hashes, deterministic split/degradation seeds, checkpointed runs, environment capture, automated tests and image-level bootstrap intervals.")
    set_after(doc, "Appendix A: Research Instruments", "Repository: https://github.com/simlexx-k/retinavessel-ai. Instruments include the data audit, frozen split manifest, machine-readable official-test plan, training/evaluation commands and provenance verifier.")
    set_after(doc, "Appendix B: Budget Details (if applicable)", "Public datasets and open-source software have no licence fee. Expected costs are Internet/data transfer, cloud GPU quota beyond free allocations if required, printing, binding and Turnitin/institutional submission charges. Confirm exact amounts with current university and service-provider rates.")
    set_after(doc, "Appendix C: Turnitin Similarity Report", "[ATTACH THE FINAL TURNITIN SIMILARITY REPORT BEFORE SUBMISSION.]")
    replace_starts(doc, "[List all references", "The verified working reference list follows and meets the template's recommended minimum of 20 sources. Confirm the final selection and citation style with the supervisor before submission.")
    examples = [p for p in doc.paragraphs if p.text.strip().startswith("Author,")]
    if examples:
        examples[0].text = "\n\n".join(REFERENCES)
        for paragraph in examples[1:]:
            paragraph.text = ""
    fill_tables(doc, proposal=True)
    format_document(doc)
    DRAFTS.mkdir(parents=True, exist_ok=True)
    doc.save(DRAFTS / "RetinaVessel_AI_Proposal_Working_Draft.docx")


def thesis() -> None:
    figures = generate_figures()
    doc = Document(TEMPLATES / "SST Thesis Project Template - Bachelors.docx")
    replace_exact(doc, "[INSERT THESIS / PROJECT TITLE IN UPPERCASE]", TITLE.upper())
    replace_exact(doc, "[CANDIDATE FULL NAME]", CANDIDATE.upper())
    replace_exact(doc, "Registration No.: [REG. NO.]", f"Registration No.: {REGISTRATION}")
    replace_starts(
        doc,
        "A Thesis/Project Submitted",
        f"A Thesis/Project Submitted in Partial Fulfilment of the Requirements for the Award of the Degree of {PROGRAMME} of The {UNIVERSITY}\nDepartment: {DEPARTMENT}\nCourse: {COURSE}\nAcademic Year: {ACADEMIC_YEAR}",
    )
    replace_exact(
        doc,
        "[MONTH, YEAR]",
        f"Submission Date: {THESIS_SUBMISSION_DATE}\nFinal Submission: {THESIS_SUBMISSION_MONTH_YEAR}\nOral Defence Date: {ORAL_DEFENCE_DATE}",
    )
    replace_starts(doc, "© [Year]", f"© 2026, {CANDIDATE}")
    replace_name_lines(doc)
    set_after(doc, "DEDICATION", DEDICATION)
    set_after(doc, "ACKNOWLEDGEMENTS", ACKNOWLEDGEMENTS)
    set_after(doc, "ABSTRACT", ABSTRACT_THESIS)
    replace_exact(doc, "[List 4–6 keywords separated by commas]", "retinal vessel segmentation, U-Net, lightweight deep learning, image quality, topology, reproducibility")
    set_after(doc, "TABLE OF CONTENTS", "[Update this automatic table in Microsoft Word after final pagination.]")
    set_after(doc, "List of Tables", "Development-validation comparison; official FIVES across-seed configuration results; official FIVES disease-group results; HRF and CHASE_DB1 external-validation results; CHASE_DB1 observer sensitivity analysis.")
    set_after(doc, "List of Figures", "Figure 1: Across-seed Dice under frozen inference across FIVES, HRF and CHASE_DB1\nFigure 2: External clDice and thin-centreline recall on HRF and CHASE_DB1")
    set_after(doc, "List of Abbreviations and Acronyms", "API – Application Programming Interface\nCNN – Convolutional Neural Network\nFIVES – Fundus Image Vessel Segmentation dataset\nFOV – Field of View\nGPU – Graphics Processing Unit\nHRF – High-Resolution Fundus dataset\nIoU – Intersection over Union")
    set_after(doc, "List of Appendices", "Appendix A: Frozen experiment plan and instruments\nAppendix B: Code and provenance records\nAppendix C: Turnitin similarity report")
    fill_common_chapters(doc, proposal=False)
    set_after(doc, "1.11 Organisation of the Study", "Chapter One introduces the problem and objectives. Chapter Two reviews theory and empirical work. Chapter Three documents the reproducible computational method. Chapter Four presents audit, model, robustness, efficiency, official-test and external-validation findings. Chapter Five summarises evidence, conclusions, recommendations and contributions.")
    set_after(doc, "3.4 Study Area (if applicable)", "No physical study area applies because the study uses public secondary datasets. The research is conducted computationally in Kenya using cloud GPU resources; dataset origins and acquisition domains are reported as external-validity factors.")
    set_after(doc, "3.8 Pilot Study (if applicable)", "Pipeline smoke tests used deliberately limited fixture and development runs to verify data loading, patch sampling, checkpoint resume, tiled inference, metrics and artifact export. These runs are excluded from scientific results.")
    replace_starts(doc, "[State and justify using appropriate formula", METHODOLOGY["3.5 Sampling Design"])
    replace_starts(doc, "[Describe and justify the sampling procedure", "The frozen FIVES development split is disease- and quality-stratified at image level. Public patient identifiers are unavailable, which is declared as a limitation. External datasets are evaluated in full.")
    replace_starts(doc, "[Describe instruments:", "Public image/mask datasets, audit and checksum tools, frozen split manifests, training/evaluation code, result tables, checkpoint hashes and the research web application are the study instruments.")
    replace_starts(doc, "[Step-by-step description", "Data acquisition, audit and development splitting preceded matched training. Three seeds were completed before aggregation and policy freeze. V6 then executed the one-time official FIVES test under the unchanged plan. V7 subsequently evaluated HRF and CHASE_DB1 without fine-tuning, resizing, threshold changes or postprocessing.")
    replace_starts(doc, "[How content, construct", "Validity is supported through literature-aligned definitions, complementary overlap/topology measures, frozen selection boundaries and external datasets. FOV and annotation limitations are reported.")
    replace_starts(doc, "[How reliability was tested", "Three predeclared seeds, deterministic manifests, exact hashes, resume-safe checkpoints, tests, environment capture and bootstrap intervals support computational reproducibility.")

    # Adapt generic respondent-oriented Chapter Four to this computational study.
    replacements = {
        "4.2 Response Rate": "4.2 Dataset and Experimental Coverage",
        "4.3 Demographic Characteristics of Respondents": "4.3 Dataset Audit and Characteristics",
        "4.4 Descriptive Statistics": "4.4 Development-Validation Performance",
        "4.5 Diagnostic / Assumption Tests (if applicable)": "4.5 Robustness, Topology and Efficiency Findings",
        "4.7 Hypothesis Testing (if applicable)": "4.7 Status of Predeclared Hypotheses",
    }
    for old, new in replacements.items():
        replace_exact(doc, old, new)
    set_after(doc, "4.1 Introduction", "This chapter records verified development, one-time official FIVES test and no-fine-tuning HRF/CHASE_DB1 external-validation evidence. Results are separated by dataset because annotation and field-of-view policies differ, and external findings did not reselect the model.")
    set_after(doc, "4.2 Dataset and Experimental Coverage", "FIVES audit covered all 800 official image–mask pairs. Seven official-training records were excluded under the pre-model policy, leaving 504 training and 89 frozen validation images; the 200-image official test remained sealed throughout development. Nine best checkpoints represented three configurations across seeds 7, 42 and 123. Each seed completed a 3 × 9 × 89 validation matrix before the frozen decision. V6 then produced 9 × 200 = 1,800 official-test records, and V7 produced 9 × (45 HRF + 28 CHASE_DB1) = 657 external records.")
    set_after(doc, "4.3 Dataset Audit and Characteristics", "The audit verified file pairing, dimensions, foreground fractions, empty/full masks, exact duplicates, cross-split matches and conflicting labels. Disease and coarse quality strata were preserved in development splitting. Public FIVES participant identifiers were unavailable, so no participant-disjoint claim is made.")
    replace_starts(doc, "[[Insert Table: Demographic Profile", "Dataset / partition | Image count\nFIVES official release | 800\nOfficial training release | 600\nDevelopment training | 504\nDevelopment validation | 89\nPre-model exclusions | 7\nOfficial test | 200 (completed once in V6)\nHRF external set | 45\nCHASE_DB1 external set | 28 images from 14 children\n\nThis computational study has no respondent demographics. The official FIVES test contains 50 images in each of four encoded disease groups; HRF contains 15 healthy, 15 diabetic-retinopathy and 15 glaucoma images.")
    set_after(doc, "4.4 Development-Validation Performance", DEVELOPMENT_RESULTS)
    set_after(doc, "4.5 Robustness, Topology and Efficiency Findings", "The degradation-trained lightweight configuration produced positive robust-minus-clean-lite mean effects for Dice, clDice and thin-centreline recall under all eight predefined degradation conditions across the three seeds. Severe contrast, illumination and noise remained challenging. Absolute thin-centreline recall was substantially lower than Dice, confirming that overlap alone concealed fine-vessel failures. Latency and parameter storage improved, while peak accelerator allocation did not.")
    replace_starts(doc, "4.6.1", "4.6.1 Audit and baseline findings")
    replace_starts(doc, "[Present results with tables", "The original dataset was verified and audited; the matched U-Net baseline provides the reference for parameter, latency and segmentation comparisons.")
    replace_starts(doc, "4.6.2", "4.6.2 Lightweight and robustness findings")
    replace_starts(doc, "[Present and interpret results", DEVELOPMENT_RESULTS)
    replace_starts(doc, "4.6.3", "4.6.3 Official FIVES test and external-validation findings")
    remaining_findings = [p for p in doc.paragraphs if p.text.strip() == "[Present and interpret results.]" ]
    if remaining_findings:
        remaining_findings[0].text = OFFICIAL_RESULTS.strip() + "\n\n" + OFFICIAL_DISEASE_RESULTS.strip() + "\n\n" + EXTERNAL_RESULTS.strip()
    placeholders = [p for p in doc.paragraphs if p.text.strip() == "[[Insert relevant tables/figures]]"]
    if placeholders:
        placeholders[0].text = "Dataset / partition | Image count\nFIVES official release | 800\nDevelopment training | 504\nDevelopment validation | 89\nPre-model exclusions | 7\nOfficial test | 200 (completed once in V6)"
    if len(placeholders) > 1:
        placeholders[1].text = "Configuration | Parameters | Dice mean ± SD | clDice mean ± SD | Thin recall mean ± SD\nStandard U-Net | 1,964,097 | 0.8124 ± 0.0147 | 0.8199 ± 0.0173 | 0.2021 ± 0.0212\nClean lightweight U-Net | 236,156 | 0.8235 ± 0.0069 | 0.8337 ± 0.0094 | 0.2579 ± 0.0513\nRobust lightweight U-Net | 236,156 | 0.8466 ± 0.0023 | 0.8572 ± 0.0040 | 0.3546 ± 0.0073"
    if len(placeholders) > 2:
        placeholders[-1].text = OFFICIAL_RESULTS_TABLE.strip() + "\n\n" + EXTERNAL_RESULTS_TABLE.strip()
    set_after(doc, "4.7 Status of Predeclared Hypotheses", "H1–H4 were assessed descriptively under the predeclared protocol rather than through null-hypothesis significance testing. H1 was supported by an 87.98% parameter reduction and lower latency with competitive segmentation. H2 was supported by positive robust-minus-clean effects under all predefined development degradations. H3 was supported because clDice and thin-centreline recall exposed differences not captured by Dice alone. H4 was supported because every configuration lost Dice on HRF and CHASE_DB1 relative to official FIVES. No post-hoc seed, threshold or configuration selection was made from test or external performance.")
    replace_starts(doc, "[Discuss each finding in relation", "The following subsections interpret the completed development, official-test and external findings against the objectives and literature while retaining the non-clinical boundary.")
    replace_starts(doc, "4.8.1", "4.8.1 Discussion of audit and baseline findings")
    replace_starts(doc, "[[Discuss findings in context", "The audit and fixed-split process address reproducibility and data-quality weaknesses identified in medical-image research. The standard U-Net provides a matched reference rather than a selectively quoted literature benchmark.")
    replace_starts(doc, "4.8.2", "4.8.2 Discussion of efficiency, robustness and topology")
    remaining_discussions = [p for p in doc.paragraphs if p.text.strip() == "[[Discuss findings]]"]
    if remaining_discussions:
        remaining_discussions[0].text = "Development findings align with evidence that carefully controlled compact U-Nets can be competitive and that overlap metrics incompletely describe tubular structures (Fu et al., 2021; Shit et al., 2021). The stable ranking strengthens the configuration decision; the absence of a GPU-memory reduction shows why efficiency claims must be metric-specific."
    replace_starts(doc, "4.8.3", "4.8.3 Discussion of official FIVES and external validation")
    remaining_discussions = [p for p in doc.paragraphs if p.text.strip() == "[[Discuss findings]]"]
    if remaining_discussions:
        remaining_discussions[0].text = "The official test preserved the development-stage configuration ranking and showed markedly lower seed variability for robust lightweight U-Net. Its 0.8110 mean Dice was below its 0.8466 development-validation mean, illustrating the optimism that can remain even with a frozen split. External Dice fell again for all configurations. Robust lightweight U-Net led HRF Dice and CHASE_DB1 topology and sensitivity, but standard U-Net narrowly led CHASE_DB1 Dice. This mixed transfer result aligns with domain-shift theory and shows why within-dataset leadership should not be converted into a universal superiority claim. Human-observer disagreement further demonstrates that annotation policy affects the apparent benchmark score."

    figure_anchor = paragraph_after(
        doc, "4.6.3 Official FIVES test and external-validation findings"
    )
    figure_anchor = insert_figure_after(
        doc,
        figure_anchor,
        figures["cross_dataset_dice"],
        "Figure 1: Across-seed mean Dice and 95% cluster-bootstrap intervals under frozen inference.",
    )
    insert_figure_after(
        doc,
        figure_anchor,
        figures["external_topology"],
        "Figure 2: External clDice and thin-centreline recall across the three configurations.",
    )

    set_after(doc, "5.1 Introduction", "This chapter synthesises the verified FIVES development, official-test and HRF/CHASE_DB1 external-validation evidence, then presents conclusions, recommendations and the study contribution within its research-only boundary.")
    replace_starts(doc, "[Summarise the key findings for each objective", "The summaries below align the completed evidence with the four study objectives.")
    replace_starts(doc, "5.2.1", "5.2.1 Audit and baseline summary")
    replace_starts(doc, "[[Key finding summary]]", "The original FIVES release was verified and audited, exclusions were predeclared, and a fixed development split supported a standard U-Net baseline.")
    replace_starts(doc, "5.2.2", "5.2.2 Lightweight and robustness summary")
    remaining_summaries = [p for p in doc.paragraphs if p.text.strip() == "[[Key finding summary]]"]
    if remaining_summaries:
        remaining_summaries[0].text = "The degradation-trained lightweight U-Net led the three-seed development metrics while using 87.98% fewer parameters and lower latency, but not lower measured GPU allocation."
    replace_starts(doc, "5.2.3", "5.2.3 Official FIVES and external-validation summary")
    remaining_summaries = [p for p in doc.paragraphs if p.text.strip() == "[[Key finding summary]]"]
    if remaining_summaries:
        remaining_summaries[0].text = "The one-time official FIVES test completed 1,800 evaluations and retained robust lightweight U-Net as the across-seed leader: Dice 0.8110 ± 0.0039, clDice 0.8194 ± 0.0057 and thin-centreline recall 0.3241 ± 0.0014. V7 added 657 external records. Robust lightweight U-Net led HRF Dice at 0.7498 and CHASE_DB1 clDice at 0.7553, but standard U-Net led CHASE_DB1 Dice at 0.7233. The external decline across all models confirmed domain shift."
    set_after(doc, "5.3 Conclusions", FINAL_CONCLUSION)
    set_after(doc, "5.4.1 Recommendations for Practice / Policy", "Retain the research-only classification of the application; preserve hash-addressed models and result provenance; report overlap, topology and sensitivity together; and state the dataset, observer and FOV policy with every score. Do not use the prototype for diagnosis, triage or treatment decisions without prospective clinical validation, governance, security review and regulatory assessment.")
    set_after(doc, "5.4.2 Recommendations for Further Research", "Investigate topology-aware training objectives, participant-aware and multi-centre datasets, calibration and threshold transport, additional observer annotations, official-versus-derived FOV sensitivity, prospective image-quality evaluation and broader hardware benchmarking. Future work should test whether domain adaptation can improve transfer without concealing dataset-specific failure modes.")
    set_after(doc, "5.5 Contribution to Knowledge", "The study contributes an auditable matched account of how compact architecture and quality-aware training affect overlap, vascular topology, thin-vessel sensitivity, robustness and efficiency across three seeds, a sealed official test and two external datasets. It shows that degradation training can strengthen within-domain performance and retain some external topology benefit, while its accuracy advantage may contract or change ranking under domain shift. The contribution also includes a hash-addressed reproducibility ledger and an end-to-end research prototype; it does not claim a novel diagnostic method.")
    set_after(doc, "Appendix A: Research Instruments", "Frozen protocol, audit report, split manifest, checkpoint plan and evaluation commands are available in the public repository: https://github.com/simlexx-k/retinavessel-ai")
    set_after(doc, "Appendix B: Raw Data / Code Excerpts (if applicable)", "The repository contains source code, executed V6 and V7 notebooks, 1,800 official-test records, 657 external-validation records, summary tables, environment snapshots and checksum manifests. Large public datasets and checkpoint archives are referenced by checksum rather than embedded in this thesis.")
    set_after(doc, "Appendix C: Turnitin Similarity Report", "[ATTACH THE FINAL TURNITIN SIMILARITY REPORT BEFORE SUBMISSION.]")
    replace_starts(doc, "[List all references cited", "Working references follow. Expand to the required 50–100 supervisor-approved sources before final thesis submission.")
    examples = [p for p in doc.paragraphs if p.text.strip().startswith("Author,")]
    if examples:
        thesis_references = REFERENCES + ["[LITERATURE EXPANSION REQUIRED: expand this verified working list to the required 50–100 supervisor-approved sources before final thesis submission.]" ]
        examples[0].text = "\n\n".join(thesis_references)
        for paragraph in examples[1:]:
            paragraph.text = ""
    fill_tables(doc, proposal=False)
    format_document(doc)
    DRAFTS.mkdir(parents=True, exist_ok=True)
    doc.save(DRAFTS / "RetinaVessel_AI_Thesis_Working_Draft.docx")


def main() -> None:
    proposal()
    thesis()
    for path in sorted(DRAFTS.glob("*.docx")):
        print(f"generated {path.relative_to(ROOT)} ({path.stat().st_size} bytes)")


if __name__ == "__main__":
    main()
