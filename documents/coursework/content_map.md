# Proposal and thesis content map

| University section | Primary project evidence | Current state |
|---|---|---|
| Background and problem | `docs/research_overview.md`, `docs/research_protocol.md` | Draftable |
| Aim, objectives, questions, hypotheses | `docs/research_protocol.md` | Frozen |
| Scope, limitations and terminology | `docs/research_protocol.md`, `docs/data_adjudication.md` | Draftable |
| Literature review | FIVES, U-Net, lightweight segmentation, topology and external-validation literature | Requires sourced synthesis |
| Conceptual framework | Image quality/training configuration → segmentation, topology and efficiency outcomes | Draftable |
| Research philosophy/design | Positivist, quantitative computational experiment | Draftable |
| Population and sampling | FIVES 800 images; frozen 504/89 development split, seven exclusions, 200 official test | Verified |
| Data collection | Public datasets, integrity audit and fixed manifests | Verified for FIVES |
| Validity/reliability | Frozen split, three seeds, hash-addressed artifacts, bootstrap intervals | Verified for development stage |
| Analysis | Dice, IoU, sensitivity, specificity, precision, clDice, thin recall, connectivity, latency and parameters | Implemented |
| Ethics | Public de-identified secondary data; research-only output; no diagnosis | Draftable, institutional review still applies |
| Development results | `provenance/aggregation/`, `docs/frozen_model_policy.md` | Verified |
| Official FIVES results | V6 notebook and output archive | Verified: 9 checkpoints, 1,800 image rows |
| HRF/CHASE_DB1 results | V7 notebook and external-validation ledger | Verified: 657 image-level records |
| Prototype | `backend/`, `frontend/`, `compose.yaml` | Implemented; minor lint cleanup pending |
| Final conclusions | Official and external evidence | Drafted from verified evidence; supervisor review pending |
