$ErrorActionPreference = 'Stop'
$diagDir = $PSScriptRoot
$outDir = [System.IO.Path]::GetFullPath((Join-Path $diagDir '..\..\figures'))
New-Item -ItemType Directory -Force -Path $outDir | Out-Null

$files = @(
  'uml_usecase',
  'uml_overview',
  'uml_sub1_exceptions_tensor',
  'uml_sub2_layers_init',
  'uml_sub3_loss_grad_io',
  'uml_sub4_optim_train',
  'uml_sub5_digitapp_core',
  'uml_sub6_cli_gui',
  'seq_1_forward_backward',
  'seq_2a_build_json',
  'seq_2b_load_npz',
  'seq_3_train_uc5',
  'seq_4_gui_uc7'
)

Push-Location $diagDir
try {
  foreach ($f in $files) {
    Write-Host "Compiling $f.tex ..."
    pdflatex -interaction=nonstopmode -halt-on-error "$f.tex" | Out-Null
    if ($LASTEXITCODE -ne 0) {
      Write-Error "Failed to compile $f.tex"
      exit 1
    }
    Move-Item -Force "$f.pdf" (Join-Path $outDir "$f.pdf")
    Remove-Item -Force "$f.aux", "$f.log" -ErrorAction SilentlyContinue
  }
  Write-Host "All $($files.Count) standalone vector PDFs compiled to $outDir"
} finally {
  Pop-Location
}
