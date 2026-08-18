# medical-symptom-checker-100k

2,000 symptom-checker records with conditions, severity, and urgency levels

## Quick Start

```bash
npm install && python scripts/generate.py
cp .env.example .env
# Edit .env with your credentials
npm run dev
```


## Tools

- **query** — Query symptoms by condition, severity, or body system
- **stats** — Get symptom statistics and condition distributions

## Docker

```bash
docker build -t medical-symptom-checker-100k .
docker run -p 8080:8080 --env-file .env medical-symptom-checker-100k
```

## Health Check

```bash
curl http://localhost:8080/health
```

## API

Connect via MCP protocol:
- **SSE endpoint:** `http://localhost:8080/sse`
- **Message endpoint:** `http://localhost:8080/message`

## License

MIT
