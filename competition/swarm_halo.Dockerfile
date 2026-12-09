FROM public.ecr.aws/whitecircle/halo:vllm-0.32.0 AS rollout
FROM public.ecr.aws/whitecircle/halo:hopper-1.3.0
COPY --from=rollout /usr/local/lib/python3.12/dist-packages/ /opt/swarm-vllm/site/
COPY --from=rollout /opt/vllm_patches/ /opt/vllm_patches/
COPY --from=rollout /opt/nccl_compat/ /opt/nccl_compat/
RUN uv pip install --target /opt/swarm-daytona/site 'daytona[v0-sdk]==2.9.0' \
    && python -c "import site; from pathlib import Path; (Path(site.getsitepackages()[0]) / 'swarm-daytona.pth').write_text('/opt/swarm-daytona/site\n')"
ENTRYPOINT []
