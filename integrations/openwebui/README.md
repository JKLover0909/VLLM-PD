# Open WebUI as a front end for Meibook (trial)

Open WebUI provides the chat UI (accounts, chat history, sharing). Meibook keeps
all business logic. The link is a single Open WebUI **Pipe Function**
(`meibook_pipe.py`) that calls Meibook's `POST /query/stream` and maps its SSE
events to Open WebUI text, status and citation events. No Meibook code changes.

## Run (Dev machine)

```bash
docker compose -f integrations/openwebui/docker-compose.openwebui.yml \
  -p meibook-openwebui-dev up -d
```

- Image pinned to `ghcr.io/open-webui/open-webui:v0.14.0`, port `0.0.0.0:3000`.
- Joins the Meibook Dev network; the pipe reaches `http://meibook-web-dev:8001`.
- Direct Ollama/OpenAI backends and background LLM tasks (titles, tags,
  follow-ups) are disabled so only Meibook answers and Meibook's per-IP rate
  limit (15 req/min) is not spent on side tasks.
- New sign-ups get role `pending` and wait for an admin.
- Admin credentials for the trial live in `~/.config/meibook-openwebui/admin.env`
  (mode 600, not in Git).

Remove: same command with `down` (add `-v` to also delete chats/users).

## Install / update the pipe

Admin Panel → Functions → "+" → paste `meibook_pipe.py` (id `meibook`), enable it
and make it global. It lists one model per Meibook mode
(`meibook.mkac`, `.mes`, `.wms`, `.cctvai`, `.qa`) and one per ready Research
topic (`meibook.research__<topic>`).

Valves:

| Valve | Who sets it | Meaning |
| --- | --- | --- |
| `MEIBOOK_API_URL` | Admin | Meibook API as seen from the container (default `http://meibook-web-dev:8001`) |
| `MEIBOOK_PUBLIC_URL` | Admin | Optional; used for report download links |
| `EMPLOYEE_ID` | Each user | Meibook employee ID; default `000000` (guest, cannot use QA) |
| `LANGUAGE` | Each user | `vi` or `ja` |

## Known limits

- Employee ID is typed by each user in User Valves; Meibook only checks that the
  ID exists (same access-gate level as the Meibook web UI). Open WebUI accounts
  are not linked to the employee directory yet.
- Research upload scope, source page previews, the robot/task UI and report
  artifact cards are Meibook-UI features; through Open WebUI you get the text
  answer and text citations only.
- All requests come from one container IP, so Meibook's per-IP rate limit is
  shared by every Open WebUI user.
- License: Open WebUI License (BSD-3 + branding clause). The "Open WebUI" name
  and logo may not be removed above 50 users per 30 days without an enterprise
  licence. LibreChat (MIT) is the permissive alternative if rebranding to
  "Meibook" is required.

## Tests

`scripts/meibook-python -m pytest tests/test_openwebui_pipe.py -q` (offline,
mocked HTTP; no Open WebUI or Meibook needed).
