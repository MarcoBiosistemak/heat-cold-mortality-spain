#!/bin/bash
# Where is the study? Queue, latest log lines of failed jobs, completed chunks, files and size.
export USER=${USER:-$(id -un)}
D=${HEATMORT_DATA:-/scratch/${USER}/heatmort_data}
echo "== queue"; squeue -u "${USER}" -o "%.12i %.22j %.8T %.10M %.9l %R" 2>/dev/null | head -60
echo "== recent failures"; grep -l -E "Error|Traceback|STOP" slurms/logs/*.err 2>/dev/null | tail -5 | while read f; do echo "-- $f"; tail -3 "$f"; done
echo "== download manifests"; for m in "${D}"/interim/manifest_*.json "${D}"/outputs/forecast/manifest_tigge.json; do [[ -f "$m" ]] && echo "$(basename "$m"): $(python3 -c "import json,sys; print(len(json.load(open(sys.argv[1]))))" "$m") chunks"; done
echo "== outputs"; ls "${D}"/outputs 2>/dev/null
echo "== files/size under ${D}: $(find "${D}" -type f 2>/dev/null | wc -l) files, $(du -sh "${D}" 2>/dev/null | cut -f1)"
{ beegfs-ctl --getquota --uid "${USER}" --mount=/scratch 2>/dev/null || beegfs-ctl --getquota --uid "${USER}" --storagepoolid=1 2>/dev/null; } | tail -2
