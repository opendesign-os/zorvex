{{- define "zorvex.name" -}}
{{- .Chart.Name | trunc 63 | trimSuffix "-" }}
{{- end }}

{{- define "zorvex.fullname" -}}
{{- if contains .Chart.Name .Release.Name }}
{{- .Release.Name | trunc 63 | trimSuffix "-" }}
{{- else }}
{{- printf "%s-%s" .Release.Name .Chart.Name | trunc 63 | trimSuffix "-" }}
{{- end }}
{{- end }}

{{- define "zorvex.labels" -}}
helm.sh/chart: {{ printf "%s-%s" .Chart.Name .Chart.Version | replace "+" "_" }}
{{ include "zorvex.selectorLabels" . }}
app.kubernetes.io/version: {{ .Chart.AppVersion | quote }}
app.kubernetes.io/managed-by: {{ .Release.Service }}
{{- end }}

{{- define "zorvex.selectorLabels" -}}
app.kubernetes.io/name: {{ include "zorvex.name" . }}
app.kubernetes.io/instance: {{ .Release.Name }}
{{- end }}

{{- define "zorvex.serviceAccountName" -}}
{{- if .Values.serviceAccount.create }}
{{- default (include "zorvex.fullname" .) .Values.serviceAccount.name }}
{{- else }}
{{- default "default" .Values.serviceAccount.name }}
{{- end }}
{{- end }}

{{- define "zorvex.secretName" -}}
{{- default (include "zorvex.fullname" .) .Values.existingSecret }}
{{- end }}

{{- define "zorvex.image" -}}
{{- $repository := required "image.repository is required: the project's image" .Values.image.repository }}
{{- printf "%s:%s" $repository (default .Chart.AppVersion .Values.image.tag) }}
{{- end }}

{{/* The slots one worker pod has: its loops times their jobs, what the KEDA target sizes against. */}}
{{- define "zorvex.workerSlots" -}}
{{- mul .Values.worker.loops .Values.worker.jobs }}
{{- end }}
