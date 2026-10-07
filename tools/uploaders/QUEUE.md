# Submission queue protocol

This folder is the hand-off between the research CLI and whoever uploads files to the contest platform: a browser
agent, an agent on another machine, or a person. The CLI writes `pending/`; the uploader moves files to `taken/` and
writes `results/`; `research.py collect` records the results in the log. Nobody else edits the log.

```
pending/   NNNN_<name>.csv + NNNN_<name>.json   files waiting to be uploaded (written by `submit`)
taken/     the same, moved here by the uploader when it starts on one
results/   NNNN_<name>.json                     the uploader's report of what the platform said
done/      files and results already recorded by `collect`, and withdrawn files
STOP       while this file exists, upload nothing
```

## Uploading
1. Take files from `pending/` in filename order, one at a time. Skip everything while `STOP` exists.
2. Read the manifest (`NNNN_<name>.json`). Never upload before its `not_before_utc`. Respect the contest's quota
   (the prompt gives it); if the platform says the quota is used, wait for its next slot.
3. Move both files to `taken/` *before* uploading. A file still in `pending/` may be withdrawn at any moment;
   one in `taken/` will not be.
4. Upload the `.csv` exactly as it is. Check the manifest's `sha256` if you can.

## Reporting
Write `results/NNNN_<name>.json` (the same name), one JSON object:

```json
{"name": "NNNN_<name>", "status": "scored", "public": 42.161, "uploaded_at": "2026-09-25T18:49:12Z", "message": ""}
```

- `status`: `scored` (the platform showed a public score), `uploaded` (accepted, no score yet; write the file again
  with `scored` when it appears), or `failed` (rejected; put the platform's words in `message`).
- `public`: the score exactly as the leaderboard shows it.
- `uploaded_at`: the platform's upload time in UTC (ISO 8601, ending in `Z`). The CLI's quota counts this time.

Never upload anything that is not in `pending/`, and never edit files in `pending/`.
