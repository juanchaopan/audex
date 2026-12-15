[CmdletBinding()]
param(
    [string]$OutDir = ''
)

Set-StrictMode -Version Latest
$ErrorActionPreference = 'Stop'
$ProgressPreference = 'SilentlyContinue'

if ([string]::IsNullOrWhiteSpace($OutDir)) {
    $OutDir = Join-Path $PSScriptRoot 'audio_cache'
}

New-Item -ItemType Directory -Force -Path $OutDir | Out-Null

$downloads = @{
    'real_en_1.wav' = 'https://huggingface.co/csukuangfj/sherpa-onnx-streaming-zipformer-en-2023-06-26/resolve/main/test_wavs/0.wav'
    'real_en_2.wav' = 'https://huggingface.co/csukuangfj/sherpa-onnx-streaming-zipformer-en-2023-06-26/resolve/main/test_wavs/1.wav'
    'real_zh_1.wav' = 'https://huggingface.co/csukuangfj/sherpa-onnx-sense-voice-zh-en-ja-ko-yue-2024-07-17/resolve/main/test_wavs/zh.wav'
    'real_ja_1.wav' = 'https://huggingface.co/csukuangfj/sherpa-onnx-sense-voice-zh-en-ja-ko-yue-2024-07-17/resolve/main/test_wavs/ja.wav'
}

foreach ($entry in $downloads.GetEnumerator()) {
    $dest = Join-Path $OutDir $entry.Key
    if (-not (Test-Path -LiteralPath $dest)) {
        Write-Host "Downloading $($entry.Key)..."
        Invoke-WebRequest -Uri $entry.Value -OutFile $dest -UseBasicParsing
    }
}

Add-Type -AssemblyName System.Speech
$sapiSamples = @(
    @{
        File = 'sapi_en_short.wav'
        Voice = 'David'
        Text = 'Good morning everyone, please confirm whether the database failover tests passed yesterday.'
    },
    @{
        File = 'sapi_en_medium.wav'
        Voice = 'Zira'
        Text = 'Thanks for joining the quarterly architecture review. The payment gateway latency spiked during peak traffic, so we need to adjust the connection pool limits before Friday afternoon.'
    }
)

foreach ($sample in $sapiSamples) {
    $dest = Join-Path $OutDir $sample.File
    if (-not (Test-Path -LiteralPath $dest)) {
        Write-Host "Synthesizing $($sample.File)..."
        $synth = New-Object System.Speech.Synthesis.SpeechSynthesizer
        try {
            $match = $synth.GetInstalledVoices() | ForEach-Object { $_.VoiceInfo.Name } | Where-Object { $_ -like "*$($sample.Voice)*" } | Select-Object -First 1
            if ($match) { $synth.SelectVoice($match) }
            $format = New-Object System.Speech.AudioFormat.SpeechAudioFormatInfo(16000, [System.Speech.AudioFormat.AudioBitsPerSample]::Sixteen, [System.Speech.AudioFormat.AudioChannel]::Mono)
            $synth.SetOutputToWaveFile($dest, $format)
            $synth.Speak($sample.Text)
        } finally {
            $synth.Dispose()
        }
    }
}

Get-ChildItem -LiteralPath $OutDir -Filter '*.wav' | Select-Object Name, Length
