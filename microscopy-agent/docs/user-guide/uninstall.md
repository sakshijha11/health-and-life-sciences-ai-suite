<!--hide_directive
```{eval-rst}
.. meta::
   :description: Uninstall the Microscopy Agent sample application.
   :keywords: uninstall, microscopy agent
```
hide_directive-->

# Uninstall

1. Stop the application (`Ctrl+C` in its terminal) and the model server:

   ```bash
   docker rm -f micro-ovms
   ```

   With Docker Compose: `docker compose -f deploy/docker-compose.yaml down -v`.
2. Remove the downloaded models: `rm -rf ~/ovms_models`.
3. Remove the application folder, including `.venv`, `var/` (uploads, runs,
   audit, sessions) and `models/`.
