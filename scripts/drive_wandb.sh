#!/usr/bin/env bash
set -euo pipefail
binary=$1
shift
project=spiced_sp_flow group=DR display=DR_2b_lr4.51e-3 tag=DR
args=()
while (($#)); do
    case "$1" in
        --wandb) ;;
        --wandb-project) project=$2; shift ;;
        --wandb-group) group=$2; shift ;;
        --wandb-run-name) display=$2; shift ;;
        --tag) tag=$2; shift ;;
        *) args+=("$1") ;;
    esac
    shift
done
base=${WANDB_BASE_URL:-https://api.wandb.ai}
run=$(od -An -N6 -tx1 /dev/urandom | tr -d ' \n')
request=(curl --silent --show-error --fail-with-body --retry 3 --netrc-optional -H 'Content-Type: application/json')
if [[ -n ${WANDB_API_KEY:-} ]]; then
    umask 077
    credentials=$(mktemp)
    trap 'rm -f "$credentials"' EXIT
    printf 'user = "api:%s"\n' "$WANDB_API_KEY" > "$credentials"
    request+=(--config "$credentials")
fi
mutation='mutation Upsert($name:String!,$model:String!,$entity:String,$group:String,$display:String,$tags:[String!]){upsertBucket(input:{name:$name,modelName:$model,entityName:$entity,groupName:$group,displayName:$display,tags:$tags}){bucket{project{name entity{name}}}}}'
result=$(jq -nc --arg query "$mutation" --arg name "$run" --arg model "$project" \
    --arg entity "${WANDB_ENTITY:-}" --arg group "$group" --arg display "$display" --arg tag "$tag" \
    '{query:$query,variables:{name:$name,model:$model,entity:(if $entity=="" then null else $entity end),group:$group,display:$display,tags:[$tag]}}' |
    "${request[@]}" "$base/graphql" --data-binary @-)
entity=$(jq -er '.data.upsertBucket.bucket.project.entity.name // error((.errors|tostring))' <<< "$result")
endpoint="$base/files/$entity/$project/$run/file_stream"
echo "W&B run $entity/$project/$run" >&2
set +e
"$binary" "${args[@]}" | (
    set -e
    offset=0
    while IFS= read -r row; do
        echo "$row"
        [[ $row == '{'* ]] || continue
        jq -nc --argjson row "$row" --argjson offset "$offset" \
            '($row+{_step:$row.agent_steps,_timestamp:now}) as $r |
            {files:{"wandb-history.jsonl":{offset:$offset,content:[($r|tojson)]},
            "wandb-summary.json":{offset:0,content:[($r|tojson)]}}}' |
            "${request[@]}" "$endpoint" --data-binary @- >/dev/null
        offset=$((offset+1))
    done
)
status=$?
set -e
jq -nc --argjson code "$status" '{complete:true,exitcode:$code}' |
    "${request[@]}" "$endpoint" --data-binary @- >/dev/null
exit "$status"
