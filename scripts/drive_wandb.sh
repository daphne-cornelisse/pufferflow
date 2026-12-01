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
if [[ -n ${DRIVE_SWEEP_CONFIG:-} && -n ${WANDB_RUN_GROUP:-} ]]; then group=$WANDB_RUN_GROUP; fi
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
# Keep swept values queryable on each W&B trial.
config=$(printf '%s\n' "${args[@]}" | jq -Rsc '
    split("\n") | map(select(test("^--((train|env|vec|policy|curriculum)\\.[^=]+|sweep\\.(metric|goal))=")) |
    capture("^--(?<key>[^=]+)=(?<val>.*)$") |
    {key:.key,value:{value:(.val | tonumber? // .)}}) | from_entries')
mutation='mutation Upsert($config:JSONString,$name:String!,$model:String!,$entity:String,$group:String,$display:String,$tags:[String!]){upsertBucket(input:{config:$config,name:$name,modelName:$model,entityName:$entity,groupName:$group,displayName:$display,tags:$tags}){bucket{project{name entity{name}}}}}'
result=$(jq -nc --arg config "$config" --arg query "$mutation" --arg name "$run" --arg model "$project" \
    --arg entity "${WANDB_ENTITY:-}" --arg group "$group" --arg display "$display" --arg tag "$tag" \
    '{query:$query,variables:{config:$config,name:$name,model:$model,entity:(if $entity=="" then null else $entity end),group:$group,display:$display,tags:[$tag]}}' |
    "${request[@]}" "$base/graphql" --data-binary @-)
entity=$(jq -er '.data.upsertBucket.bucket.project.entity.name // error((.errors|tostring))' <<< "$result")
endpoint="$base/files/$entity/$project/$run/file_stream"
echo "W&B run $entity/$project/$run" >&2
upload_video() {
    local file=$1 relative=$2 result url
    local mutation='mutation Files($entity:String!,$project:String!,$run:String!,$files:[String!]!){createRunFiles(input:{entityName:$entity,projectName:$project,runName:$run,files:$files}){uploadHeaders files{name uploadUrl}}}'
    result=$(jq -nc --arg query "$mutation" --arg entity "$entity" --arg project "$project" \
        --arg run "$run" --arg file "$relative" \
        '{query:$query,variables:{entity:$entity,project:$project,run:$run,files:[$file]}}' |
        "${request[@]}" "$base/graphql" --data-binary @-)
    url=$(jq -er '.data.createRunFiles.files[0].uploadUrl // error((.errors|tostring))' <<< "$result")
    local headers=()
    while IFS= read -r header; do headers+=(-H "$header"); done < <(
        jq -r '.data.createRunFiles.uploadHeaders[]?' <<< "$result")
    curl --silent --show-error --fail --retry 3 "${headers[@]}" --upload-file "$file" "$url" >/dev/null
    jq -nc --arg file "$relative" '{complete:false,failed:false,uploaded:[$file]}' |
        "${request[@]}" "$endpoint" --data-binary @- >/dev/null
}
set +e
DRIVE_WANDB_RUN_ID="$run" DRIVE_WANDB_STREAM=1 "$binary" "${args[@]}" | (
    set -e
    offset=0
    summary="{}"
    while IFS=$'\t' read -r dir row; do
        echo "$row"
        [[ $row == '{'* ]] || continue
        relative=$(jq -r '."render/self_play".path // empty' <<< "$row")
        if [[ -n $relative ]]; then
            upload_video "$dir/$relative" "$relative"
            digest=$(sha256sum "$dir/$relative")
            row=$(jq -c --arg digest "${digest%% *}" '."render/self_play".sha256=$digest' <<< "$row")
        fi
        summary=$(jq -nc --argjson previous "$summary" --argjson row "$row" '$previous+$row')
        jq -nc --argjson summary "$summary" --argjson row "$row" --argjson offset "$offset" \
            '($row+{_step:$row.agent_steps,_timestamp:now}) as $r |
            {files:{"wandb-history.jsonl":{offset:$offset,content:[($r|tojson)]},
            "wandb-summary.json":{offset:0,content:[(($summary+$r)|tojson)]}}}' |
            "${request[@]}" "$endpoint" --data-binary @- >/dev/null
        offset=$((offset+1))
    done
)
status=$?
set -e
jq -nc --argjson code "$status" '{complete:true,exitcode:$code}' |
    "${request[@]}" "$endpoint" --data-binary @- >/dev/null
exit "$status"
