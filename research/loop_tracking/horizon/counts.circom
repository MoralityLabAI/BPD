pragma circom 2.1.6;

include "circomlib/circuits/poseidon.circom";
include "circomlib/circuits/comparators.circom";

// A single ordered trajectory with a matched detached arm. No zero
// margins are permitted by the host when constructing this bit table.
template Counts() {
    signal input bits[128];
    signal input context[2];
    signal input nonce;
    signal output tag;
    signal output hits[2][3];
    var packed = 0;
    for (var i=0; i<128; i++) {
        bits[i]*(bits[i]-1) === 0;
        packed += bits[i]*(2**i);
    }
    component h = Poseidon(4);
    h.inputs[0] <== context[0];
    h.inputs[1] <== context[1];
    h.inputs[2] <== packed;
    h.inputs[3] <== nonce;
    tag <== h.out;

    signal l[2][28];
    signal r[2][28];
    signal selected[2][28];
    component below4[2][2];
    component below8[2];
    for (var a=0; a<2; a++) {
        var n = 0;
        var s = 112+8*a;
        var pairs = 0;
        var quartets[2] = [0,0];
        var all = 0;
        for (var i=0; i<8; i++) {
            for (var j=i+1; j<8; j++) {
                var k = n*4;
                l[a][n] <== bits[k] + bits[s+j]*(bits[k+1]-bits[k]);
                r[a][n] <== bits[k+2] + bits[s+j]*(bits[k+3]-bits[k+2]);
                selected[a][n] <== l[a][n] + bits[s+i]*(r[a][n]-l[a][n]);
                if (i\2 == j\2) { pairs += selected[a][n]; }
                if (i\4 == j\4) { quartets[i\4] += selected[a][n]; }
                all += selected[a][n];
                n++;
            }
        }
        for (var q=0; q<2; q++) {
            below4[a][q] = LessThan(3);
            below4[a][q].in[0] <== quartets[q];
            below4[a][q].in[1] <== 5;
        }
        below8[a] = LessThan(5);
        below8[a].in[0] <== all;
        below8[a].in[1] <== 21;
        hits[a][0] <== pairs;
        hits[a][1] <== 2-below4[a][0].out-below4[a][1].out;
        hits[a][2] <== 1-below8[a].out;
    }
}

template Batch(N) {
    signal input bits[N][128];
    signal input context[N][2];
    signal input nonce[N];
    signal output tag[N];
    signal output total[2][3];
    component row[N];
    for (var i=0; i<N; i++) {
        row[i] = Counts();
        row[i].nonce <== nonce[i];
        for (var t=0; t<128; t++) { row[i].bits[t] <== bits[i][t]; }
        for (var t=0; t<2; t++) { row[i].context[t] <== context[i][t]; }
        tag[i] <== row[i].tag;
    }
    for (var a=0; a<2; a++) {
        for (var k=0; k<3; k++) {
            var count = 0;
            for (var i=0; i<N; i++) { count += row[i].hits[a][k]; }
            total[a][k] <== count;
        }
    }
}

component main {public [context]} = Batch(5);
