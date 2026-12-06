FROM public.ecr.aws/whitecircle/halo:vllm-0.32.0 AS rollout
FROM public.ecr.aws/whitecircle/halo:blackwell-1.3.0
COPY --from=rollout /usr/local/lib/python3.12/dist-packages/ /opt/swarm-vllm/site/
COPY --from=rollout /opt/vllm_patches/ /opt/vllm_patches/
COPY --from=rollout /opt/nccl_compat/ /opt/nccl_compat/
ENTRYPOINT []
