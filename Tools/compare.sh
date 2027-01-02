#!/bin/zsh
# What became of the shaders after a change of this package. Most changes mean to leave them alone, or to change only some.
#
#     mkdir before after
#     SHADERS=$PWD/before swift test          # without the change
#     SHADERS=$PWD/after swift test           # with it
#     Tools/compare.sh before after [lines]
#
# A file is called after its shader and its text. So the same shader is the same file, and one that changed is compared with the one of its name that is most like it.
set -eu
before=$1 after=$2 lines=${3:-12}
gone=(${(f)"$(comm -23 <(cd $before && ls) <(cd $after && ls))"}) new=(${(f)"$(comm -13 <(cd $before && ls) <(cd $after && ls))"})
same=$(comm -12 <(cd $before && ls) <(cd $after && ls) | wc -l)
integer changed=0
for g in $gone; do
    best= fewest=1000000
    for n in $new; do
        [[ ${n%.*.txt} == ${g%.*.txt} ]] || continue
        # Numbers of values move when something is put before them, and that says nothing.
        count=$(diff <(sed 's/%[0-9]*/%/g; s/block [0-9]*/block/g' $before/$g) <(sed 's/%[0-9]*/%/g; s/block [0-9]*/block/g' $after/$n) | grep -c '^[<>]' || true)
        if (( count < fewest )); then best=$n fewest=$count; fi
    done
    [[ -n $best ]] || continue
    new=(${new:#$best}) gone=(${gone:#$g}) changed+=1
    print "\n${g%.*.txt}: $fewest lines"
    diff <(sed 's/%[0-9]*/%/g; s/block [0-9]*/block/g' $before/$g) <(sed 's/%[0-9]*/%/g; s/block [0-9]*/block/g' $after/$best) | grep '^[<>]' | head -$lines || true
done
print "\n${same// /} the same, $changed changed, ${#new} new, ${#gone} gone"
for n in $new; do print "new:  $n"; done
for g in $gone; do print "gone: $g"; done
(( changed + ${#new} + ${#gone} == 0 ))
