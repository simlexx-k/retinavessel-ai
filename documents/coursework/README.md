# Coursework documents

This directory keeps the university-supplied Word templates separate from the
generated working drafts.

## Source templates

The files under `templates/` are local byte-identical copies of the two
university originals. They are intentionally excluded from Git.

| Template | SHA-256 |
|---|---|
| `SST Proposal Template - Bachelors.docx` | `3be97310beb3b20ec6edd4990c2616b6436a49753f18bdf27a0fa436ec9a088f` |
| `SST Thesis Project Template - Bachelors.docx` | `856cf0d7a15fddac58686d59340c600cf3b638661821da20462a3d79b1b202b0` |

Do not edit the files under `templates/`. Generated documents belong under
`drafts/`.

## Local particulars

Copy `project_particulars.example.json` to `project_particulars.json` and fill
the local copy with the candidate, registration, programme, supervisor, dates,
dedication and acknowledgements. The populated file is ignored by Git.

Generate both drafts with:

```bash
pip install -r documents/coursework/requirements.txt
python scripts/generate_coursework_drafts.py
```

The university templates and generated Word files remain local under
`templates/` and `drafts/` respectively.

## Outstanding administrative values

- Confirmed proposal submission date
- Candidate and supervisor signature dates
- Final Turnitin similarity reports

## Drafting boundary

The proposal can be completed from the frozen protocol and verified results.
The thesis incorporates the completed V6 official FIVES test and V7 HRF /
CHASE_DB1 external validation. It remains a working draft until supervisor
review, literature expansion, automatic table-of-contents updates, Turnitin and
the remaining administrative signatures are complete.
