# Finishing the matched GPU experiment

When asked what remains for the inference project or to finish the NVIDIA run, start with [MATCHED_GPU.md](MATCHED_GPU.md). The five Apple M5 Pro cases are complete and archived in `report/data/matched_gpu_macbook.json`. The remaining experiment is to run the five matched cases on the NVIDIA GPU, produce the paired comparison, and update the progress report.

Use the shared packed-weight bundle and the pinned protocol in that guide. Verify CUDA and the Triton tests on the actual NVIDIA GPU before recording timings. Keep the original MacBook measurements and the shared model revisions, artifact hashes, and token IDs intact. If a case fails, diagnose it on CUDA and record any implementation changes that affect the measurements.

Save the NVIDIA trial JSON and generated comparison to the paths in the guide. Use those outputs to update the matched GPU section and rebuild the PDF. Report which cases ran and any remaining blockers.
