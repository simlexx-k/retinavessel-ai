# Product

<!-- impeccable:product-schema 1 -->

## Platform

web

## Stack

Next.js App Router with TypeScript and React. Browser requests use same-origin
Next.js route handlers, which proxy to the separately packaged FastAPI service.
The full application is deployable through Docker Compose.

## Users

The primary user is a student researcher, supervisor, technical evaluator, or
computer-vision practitioner inspecting retinal-vessel segmentation behavior.
They upload a fundus photograph, choose a registered research checkpoint,
configure rendering, run inference, compare the source with the output, and
download the resulting PNG.

## Product Purpose

RetinaVessel AI is a working research prototype for native-resolution retinal
blood-vessel segmentation. Success means the user can move from a local fundus
image to an inspectable mask or overlay while retaining the model identity,
threshold, image resolution, latency, and research-use boundary.

## Positioning

The product joins a lightweight, externally validated segmentation model with
an evidence-led inspection workflow: it exposes reproducible inference facts
and aligned source/result comparison rather than presenting a diagnostic claim.

## Operating Context

The application runs locally or as a two-service Docker Compose stack. The
frontend communicates with FastAPI through `/api` proxy routes. Uploaded images
are sent to the configured inference server and are not stored by the frontend.
The interface must remain effective on desktop research workstations, laptops,
and narrow mobile screens used for demonstration.

## Capabilities and Constraints

- Accept one PNG, JPEG, WebP, TIFF, or BMP fundus image up to 25 MB.
- Load the backend model registry and service readiness state.
- Produce a binary mask or red-vessel overlay with adjustable threshold and
  overlay opacity.
- Compare source and result, zoom the viewport, download the output, and show
  returned inference metadata.
- Keep browser traffic same-origin; the internal FastAPI service remains on
  port 8000 and is not addressed directly from browser code.
- Never present the prototype as a diagnostic, screening, triage, treatment,
  or clinical decision-support product.

## Brand Commitments

Use the name RetinaVessel AI. Keep an immediately visible research-only and
non-clinical-use notice. Preserve light, dark, and system theme selection.

## Evidence on Hand

- Frozen model facts and limitations: `docs/model_card_v1.0.1.md`.
- Research and external-validation findings: `docs/` and `provenance/`.
- Live model and service metadata: `/api/models` and `/api/health`.
- Real user-supplied source images and inference outputs; do not fabricate
  patient records, diagnoses, benchmark claims, or clinical measurements.

## Product Principles

- Keep the image and its aligned output visually dominant.
- Make system state, model identity, and inference settings inspectable.
- Prefer familiar analysis controls over decorative interaction.
- Separate research evidence from clinical interpretation.
- Preserve privacy expectations and avoid retaining user uploads.

## Accessibility & Inclusion

Target keyboard-complete operation, visible focus, reduced-motion support,
semantic status announcements, sufficient contrast, and responsive layouts
without hiding core inference actions.
