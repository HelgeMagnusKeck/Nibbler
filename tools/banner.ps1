# Prints Nibbler's banner at the top of the server window, like a login banner: the mark (a brain with a Pac-Man
# mouth, docs/brand/mark.py) and the block-letter word in the console's own text colour, plus one line about this server.
# Plain ASCII source (glyphs from code points), so Windows PowerShell 5.1 reads it too.
#   banner.ps1 [-Info 'text']
param([string]$Info = '')

$E = [char]27
# The word with placeholders: # full block, 7 and F the upper corners, J and L the lower ones, | and = the lines.
$Logo = @(
    '###7   ##7 ##7 ######7  ######7  ##7      #######7 ######7 '
    '####7  ##| ##| ##F==##7 ##F==##7 ##|      ##F====J ##F==##7'
    '##F##7 ##| ##| ######FJ ######FJ ##|      #####7   ######FJ'
    '##|L##7##| ##| ##F==##7 ##F==##7 ##|      ##F==J   ##F==##7'
    '##| L####| ##| ######FJ ######FJ #######7 #######7 ##|  ##|'
    'L=J  L===J L=J L=====J  L=====J  L======J L======J L=J  L=J'
)
$Glyph = @{ '#' = [string][char]0x2588; '7' = [string][char]0x2557; 'F' = [string][char]0x2554; 'J' = [string][char]0x255D
            'L' = [string][char]0x255A; '|' = [string][char]0x2551; '=' = [string][char]0x2550; ' ' = ' ' }
# The mark at 33 x 28 pixels, two pixel rows a text row: # full block, ^ upper half, _ lower half. Pasted from
# python -I docs/brand/mark.py --console; change the mark there, not here.
$Mark = @(
    '         _____  ##______         '
    '       _###### ##########_       '
    '   _##########_ #############_   '
    '  _############ ##############_  '
    ' #######^###### #############^   '
    '########_ ^##############^^      '
    '##########__ ^^^^^^^##^^         '
    '####################             '
    '^####################__          '
    ' ^#######################_       '
    '  ^###########_________#####_    '
    '   ^######################^^     '
    '    ##################^^         '
    '     ^^###^^                     '
)
$Pixel = @{ '#' = [string][char]0x2588; '^' = [string][char]0x2580; '_' = [string][char]0x2584; ' ' = ' ' }

function Fg([string]$Hex) { "$E[38;2;$([Convert]::ToInt32($Hex.Substring(0, 2), 16));$([Convert]::ToInt32($Hex.Substring(2, 2), 16));$([Convert]::ToInt32($Hex.Substring(4, 2), 16))m" }
function Draw([string]$Row, [hashtable]$Map) { $s = ''; foreach ($ch in $Row.ToCharArray()) { $s += $Map[[string]$ch] }; $s }

# One colour: the console's own text colour for the mark, the word and the tagline (white on the usual dark window,
# and still readable on a light one), the brand's secondary grey for the facts.
$Reset = "$E[0m"; $Dim = Fg '9c9c9c'
$out = [Text.StringBuilder]::new()
[void]$out.AppendLine()
for ($r = 0; $r -lt $Mark.Count; $r++) {
    $line = '  ' + (Draw $Mark[$r] $Pixel) + '   '
    if ($r -ge 3 -and $r -le 8) {   # the word beside the middle of the mark
        $line += (Draw $Logo[$r - 3] $Glyph)
    } elseif ($r -eq 10) {
        $line += 'streams 4-bit weights at memory speed'
    } elseif ($r -eq 11) {
        $line += $Dim + 'Qwen4-35B-A3B  NVFP4  DFlash 2  C++ & CUDA'
    }
    [void]$out.AppendLine($line.TrimEnd() + $Reset)
}
if ($Info) { [void]$out.AppendLine(); [void]$out.AppendLine("  $Dim$Info$Reset") }
[void]$out.AppendLine()
[Console]::Write($Reset + $out.ToString())
