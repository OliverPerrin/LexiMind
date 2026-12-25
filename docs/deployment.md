# Book-discovery deployment

Production: **https://leximind-five.vercel.app**

**Current release, 24 December 2026:** the redesigned site with **501 works, 486 of
them with descriptions**, from commit `7da0089`, deployed from `web/` with
`vercel deploy --prod`. The project does not deploy automatically from GitHub.
The Hugging Face Space still runs an older copy of the demo from March 2026.

## Re-deploy

From `web/`, run the checks in [web/README.md](../web/README.md), then:

```sh
npx vercel deploy --prod
```

The project association is in ignored `.vercel/` files. On a new machine, use
`vercel link --project leximind --scope oliverperrins-projects` first. There are no
application secrets or database migrations. Deployments currently use the CLI;
set the repository root to `web` before enabling Git-connected builds.
