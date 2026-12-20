# syntax=docker/dockerfile:1.7
# AgentForge Frontend (React + Vite + TypeScript -> Nginx SPA)
# Multi-stage build serving static assets and proxying /api + /health to backend.

FROM node:20-alpine AS builder

WORKDIR /build

# Install dependencies cleanly from lockfile for reproducible builds
COPY package.json package-lock.json ./
RUN npm ci

COPY . .

# Empty default keeps requests same-origin so Nginx proxies /api & /health in Docker Compose.
# Override via --build-arg VITE_API_BASE_URL=https://api.example.com when hosting separately.
ARG VITE_API_BASE_URL=
ENV VITE_API_BASE_URL=${VITE_API_BASE_URL}

RUN npm run build

# ----------------------------------------------------------------------------
FROM nginx:1.27-alpine AS runtime

COPY nginx.conf /etc/nginx/conf.d/default.conf
COPY --from=builder /build/dist /usr/share/nginx/html

EXPOSE 80

HEALTHCHECK --interval=30s --timeout=5s --start-period=10s --retries=3 \
    CMD wget -qO- http://127.0.0.1/nginx-health >/dev/null 2>&1 || exit 1

CMD ["nginx", "-g", "daemon off;"]
