# Script pour garder le PC éveillé pendant l'exécution du script Python
# Version adaptée pour votre commande spécifique

Add-Type @"
using System;
using System.Runtime.InteropServices;

public class AntiSleep {
    [FlagsAttribute]
    public enum EXECUTION_STATE : uint {
        ES_SYSTEM_REQUIRED = 0x00000001,
        ES_CONTINUOUS = 0x80000000
    }

    [DllImport("kernel32.dll", CharSet = CharSet.Auto, SetLastError = true)]
    static extern EXECUTION_STATE SetThreadExecutionState(EXECUTION_STATE esFlags);

    public static void PreventSleep() {
        SetThreadExecutionState(
            EXECUTION_STATE.ES_SYSTEM_REQUIRED | 
            EXECUTION_STATE.ES_CONTINUOUS
        );
    }

    public static void AllowSleep() {
        SetThreadExecutionState(EXECUTION_STATE.ES_CONTINUOUS);
    }
}
"@

Write-Host ""
Write-Host "========================================" -ForegroundColor Cyan
Write-Host "   LANCEMENT DU SCRIPT PYTHON" -ForegroundColor Cyan
Write-Host "========================================" -ForegroundColor Cyan
Write-Host ""

try {
    # ACTIVE le mode anti-sommeil
    [AntiSleep]::PreventSleep()
    Write-Host "✅ Mode anti-sommeil active - Le PC ne se mettra PAS en veille" -ForegroundColor Green
    Write-Host ""
    
    # Affiche l'heure de début
    Write-Host "📅 Debut : $(Get-Date -Format 'HH:mm:ss')" -ForegroundColor Cyan
    Write-Host ""
    
    # Lance votre commande Python
    Write-Host "🚀 Lancement de l'analyse..." -ForegroundColor Yellow
    Write-Host "Commande : python experiments\run_all_loso_fast.py --dataset physionet --data_path data/physionet --n_classes 3 --n_channels 64 --max_train_per_subj 30" -ForegroundColor Gray
    Write-Host ""
    
    # ----- VOTRE COMMANDE CI-DESSOUS -----
    python experiments\run_all_loso_fast.py --dataset physionet --data_path data/physionet --n_classes 3 --n_channels 64 --max_train_per_subj 30
    
    Write-Host ""
    Write-Host "✅ Script Python termine avec succes." -ForegroundColor Green
    Write-Host "📅 Fin : $(Get-Date -Format 'HH:mm:ss')" -ForegroundColor Cyan
}
finally {
    # DESACTIVE le mode anti-sommeil
    [AntiSleep]::AllowSleep()
    Write-Host "🔄 Mode anti-sommeil desactive - Parametres de veille restaures" -ForegroundColor Yellow
}

Write-Host ""
Write-Host "Appuyez sur une touche pour fermer..." -ForegroundColor Gray
$null = $Host.UI.RawUI.ReadKey("NoEcho,IncludeKeyDown")