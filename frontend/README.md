# React + Vite

This template provides a minimal setup to get React working in Vite with HMR and some ESLint rules.

Currently, two official plugins are available:

- [@vitejs/plugin-react](https://github.com/vitejs/vite-plugin-react/blob/main/packages/plugin-react) uses [Oxc](https://oxc.rs)
- [@vitejs/plugin-react-swc](https://github.com/vitejs/vite-plugin-react/blob/main/packages/plugin-react-swc) uses [SWC](https://swc.rs/)

## React Compiler

The React Compiler is not enabled on this template because of its impact on dev & build performances. To add it, see [this documentation](https://react.dev/learn/react-compiler/installation).

## Expanding the ESLint configuration

If you are developing a production application, we recommend using TypeScript with type-aware lint rules enabled. Check out the [TS template](https://github.com/vitejs/vite/tree/main/packages/create-vite/template-react-ts) for information on how to integrate TypeScript and [`typescript-eslint`](https://typescript-eslint.io) in your project.

## Live Backend Smoke

Run the live-backed browser smoke from `frontend/` after local Postgres and Redis are available:

```sh
npm run test:e2e:live
```

This starts the real FastAPI backend on `http://localhost:8011` with `E2E_TEST_MODE=true`, starts Vite on `http://localhost:5173`, and runs `e2e/live-backed-smoke.spec.js`. The test mode keeps model/provider calls deterministic while still exercising the real frontend, backend routes, Postgres, Redis, PDF upload, chat persistence, PDF deletion, and logout flow.
