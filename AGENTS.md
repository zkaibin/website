# Agent notes

For HTML, CSS, and client-side JavaScript or TypeScript (UI, layout, styling, forms, accessibility, and in-browser behavior), use the Modern Web Guidance skill at `.agents/skills/modern-web-guidance` before writing the change. Search, then retrieve the matching guide:

```sh
npx -y modern-web-guidance@latest search "<2-5 word query>"
npx -y modern-web-guidance@latest retrieve "<guide-id>"
```

This site is a Vite app, not a browser extension. Do not install or follow the chrome-extensions skill. Skip this skill for backend, CI, and non-UI tooling.
