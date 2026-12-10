# Prints Nibbler's banner at the top of the server window, like a login banner: the critter eating nibbles and
# the block-letter logo of the README (docs/readme/banner.svg), in 24-bit colour, plus one line about this server.
# Plain ASCII source (glyphs from code points), so Windows PowerShell 5.1 reads it too.
#   banner.ps1 [-Info 'text']
param([string]$Info = '')

$E = [char]27
$Full = [string][char]0x2588
# The logo with placeholders: # full block, 7 and F the upper corners, J and L the lower ones, | and = the lines.
$Logo = @(
    '###7   ##7 ##7 ######7  ######7  ##7      #######7 ######7 '
    '####7  ##| ##| ##F==##7 ##F==##7 ##|      ##F====J ##F==##7'
    '##F##7 ##| ##| ######FJ ######FJ ##|      #####7   ######FJ'
    '##|L##7##| ##| ##F==##7 ##F==##7 ##|      ##F==J   ##F==##7'
    '##| L####| ##| ######FJ ######FJ #######7 #######7 ##|  ##|'
    'L=J  L===J L=J L=====J  L=====J  L======J L======J L=J  L=J'
)
$Glyph = @{ '#' = $Full; '7' = [string][char]0x2557; 'F' = [string][char]0x2554; 'J' = [string][char]0x255D
            'L' = [string][char]0x255A; '|' = [string][char]0x2551; '=' = [string][char]0x2550; ' ' = ' ' }
# The critter, one character a pixel (drawn two cells wide): Y antennae, D outline, P body, W eye, K pupil,
# C cheek, F feet. Rows 6 to 8 are its open mouth.
$Sprite = @(
    '...Y......Y...'
    '....D....D....'
    '...DDDDDDDD...'
    '..DPPPPPPPPD..'
    '.DPWWPPPWWPPD.'
    '.DPWKPPPWKPPD.'
    '.DPPPPPPPPP...'
    '.DPCCPPPPP....'
    '.DPPPPPPPPP...'
    '..DPPPPPPPPD..'
    '...DDDDDDDD...'
    '....FF..FF....'
)
$Pix = @{ Y = 'facc15'; D = '6d28d9'; P = 'a78bfa'; W = 'f8fafc'; K = '0f0a1e'; C = 'f472b6'; F = '7c3aed' }
$Stops = @('5eead4', '60a5fa', 'a78bfa', 'f472b6')   # the logo's gradient, left to right

function Fg([string]$Hex) { "$E[38;2;$([Convert]::ToInt32($Hex.Substring(0, 2), 16));$([Convert]::ToInt32($Hex.Substring(2, 2), 16));$([Convert]::ToInt32($Hex.Substring(4, 2), 16))m" }
function Blend([double]$T) {   # the gradient at 0..1
    $T = [Math]::Max(0.0, [Math]::Min(1.0, $T)) * ($Stops.Count - 1)
    $i = [Math]::Min([int][Math]::Floor($T), $Stops.Count - 2); $f = $T - $i
    $a = $Stops[$i]; $b = $Stops[$i + 1]; $hex = ''
    foreach ($k in 0, 2, 4) {
        $x = [Convert]::ToInt32($a.Substring($k, 2), 16); $y = [Convert]::ToInt32($b.Substring($k, 2), 16)
        $hex += ([int][Math]::Round($x + ($y - $x) * $f)).ToString('x2')
    }
    return $hex
}

$Reset = "$E[0m"; $Dim = Fg '8b93a7'; $Text = Fg 'e5e7eb'
$Nibbles = @(@('1011', 'f472b6'), @('0110', 'a78bfa'), @('1101', '60a5fa'), @('0011', '5eead4'), @('1110', '60a5fa'))
$w = $Logo[0].Length
$out = [Text.StringBuilder]::new()
[void]$out.AppendLine()
for ($r = 0; $r -lt $Sprite.Count; $r++) {
    $line = '  '
    foreach ($ch in $Sprite[$r].ToCharArray()) {
        if ($ch -eq '.') { $line += '  ' } else { $line += (Fg $Pix[[string]$ch]) + $Full + $Full }
    }
    $line += $Reset + '   '
    if ($r -ge 1 -and $r -le 6) {   # the logo beside the critter's head
        $row = $Logo[$r - 1]
        for ($c = 0; $c -lt $w; $c++) { $line += (Fg (Blend ($c / ($w - 1)))) + $Glyph[[string]$row[$c]] }
    } elseif ($r -eq 7) {   # the nibbles flying into the open mouth
        $line = $line.Substring(0, $line.Length - 3) + (Fg 'facc15') + ' . ' + $Reset
        foreach ($n in $Nibbles) { $line += (Fg $n[1]) + $n[0] + '  ' }
    } elseif ($r -eq 9) {
        $line += $Text + 'streams 4-bit weights at memory speed'
    } elseif ($r -eq 10) {
        $line += $Dim + 'Qwen4-35B-A3B  NVFP4  DFlash 2  C++ & CUDA'
    }
    [void]$out.AppendLine($line + $Reset)
}
if ($Info) { [void]$out.AppendLine(); [void]$out.AppendLine("  $Dim$Info$Reset") }
[void]$out.AppendLine()
[Console]::Write($out.ToString())
