# SPDX-License-Identifier: Apache-2.0
# Copyright 2026 Guillaume Baud and the Left to Solve contributors.
# Modified from tgg6956g2z-bot #303386 (b750626fcd61aa5c00314882737cf2700e9af930).
# Two projection passes, internal link splits, compressed iteration, cutoff and rate.
# Modified by tgg6956g2z-bot with Codex (gpt-6). New depth-conditioned
# selection costs, catalogue generation and rate. Derived from rongou #296109.
# Changes by rongou with Codex (gpt-6.3-astra), December 2026.
# Based on 7fff-zip #294357, in turn adapted from Ajaypal260 #285404.
# New predecessor pruning, packed index, temporary key compression,
# allocation limits, chunked audit, larger state space and growth test.
"""Lower bound for fixed polyiamonds by an audited contact transfer.

Modified from jaykobdetar #268155 (5ba9e08b6faff9e34b61ff1493ba3a369329950a).
The gap recurrence, coalesced projections and integral row test come
from Ajaypal260. The scores from #303386 were trained using states from the zainhash ranking.
The independently checked integer inequality is insensitive to the
choice of proposal algorithm. See README.md for references and changes.
"""

import base64
import hashlib
import json
import os
import resource
import sys
import time
import zlib
from fractions import Fraction
from itertools import pairwise

for variable in (
    "OPENBLAS_NUM_THREADS",
    "MKL_NUM_THREADS",
    "OMP_NUM_THREADS",
    "BLIS_NUM_THREADS",
    "NUMEXPR_NUM_THREADS",
    "VECLIB_MAXIMUM_THREADS",
):
    os.environ[variable] = "1"
import numpy as np

# Heuristic costs from a width-17 pilot. The checks do not trust them.
SCORES = (
    "c-ripcYIsb`Nr|R@|0{#SJT$C<-LdY_TE$8cI-GFalDc^dqP4M*@^Ag*&9OG6bcktpoI?FQd*$wZrajPTIhuG<NoeBSJIViDa3*9^Zao?c3$p%bY2h"
    "qdA>UD3DK!YG6Y@F<)3s>At50lAt50lAt50lAt50lAt50lA^mp=h2Q9cNCOfQ5)u*;5)u*;5)u*;5)u*;5)#sl3x(h4f=B}r5)u*;5)u*;5)u*;5)u"
    "*;5)u;9jf<sEBS}_HHg$m?&AFfgDtx{LqOOgXj4tT%&$^)B@kmHWNJvOXNJvOXNJvOXNJvQkc%dvD6%c7a7epG6kdTm&kdTm&kdTm&kdTm&kdSU%C<"
    "{jgL>kZqkp?6rBqSsxBqSsxBqSsxBqSsxq#GB@m;n;uERX|dxGs3UmL!8S(y34La_1FTh73=J{8<ag{D00o#9ESU!!_pm6{3z2o`R@tBa)*l8b!%WK"
    "}nKap}&H-Ym_Jdd<uch|A5T@tIShKl88nZbopmp&>s~@NJvOXNJvOXNJvOXNJ#&qLU}tfN2CFT{fIQ63%VfEfP{pEgoK2IgoK2IgoK2IbmKyKJ2FS4"
    "0fqgDG@uK*Aku(@goK2IgoK2IgoK2IgoJeCVwo~QA`C9NEY}6sT6|JxPa&wG8HC1}?wp#rBTpNkkgo^-2A-0e?_1D;OCBiX%{R}4|4IJ!nd{9rV$L%"
    "9xr1JL#=Mo^G&~l_L;DXm54`gKK=a_jvaDiOzNMsB(mlbI6Ag=rM9fswznzt5D(awKM)w8<NpeM^11F;6U?HryAwCD!6_s_z^seDbMJ-DS1yvZhHN;"
    "k$V!<`G+96mVYTI3p3MnX0HRBp<d0+gG-scJgjf)BTQH;4_;t)^h&s;^4JON|QX<99hXUt`zdkN8JGdEK!?^(r_%{TAasQ3d|`BUHZth_Nk+iT^mLx"
    "lXg&8a5(U3ma=s_lQ6)Ar9`9;ogA0&{NvS!qn-ZBO&LNe7?ha}%~d!so(InL_F>Nq)4yLJmm^IQ|N0B*~BRS4f%tp8rSPfcank3FhR#()^eImFDP=3"
    "M3>XBqSsxBqSsxBqSuH|4|{*fJg%(4Tv-#(tt<<A`OT%AR!?kAt50lAt50lAt50l-MA2GxIWUbZX+TMh&23jNW;(nfJg%(4Tv-#(tw17goK2IgoK2I"
    "goK2Ig!G>zII}-EJHtB>#<Vu--_p}S>YU?~x9>j$!sRUY1b#2lkRPC+F@q|g3OPC-4-@6V%Fmrg8Zc7{APt%GNP}xzfgcZ@$$tUU*+A7YFY>0%jah;"
    "6_W6wErdxLhFsJi&e+8W<Z}(lGz0kioe7SzjH*H<0xyImHG@h%Ow{lz$Uz%@Av{ve)%xv)0^10)tr6YmbZoZ~@p8vMvC1si_R=&mF6|-amS4K20Ard"
    "fC*}*HUJX2u{uC+D{L((Ap=?7dDW-4B^A-uFzm5J-i3fp1_w{l~}?PEL{W-M%79pb1?HsRXB+5uP~YP+aM8H-jQ#SISUD6X*%Zb>0Y9#1^7Ia&!Hg<"
    "A@XJMnx=_Xhc@qdXzMeVC_)=6IgDwhz}?`)JZ2zUv9D0^Y%HS}j)t^H%5~9oa{SF>}evy`iPe2^w5iSkVIuyv8N`x#sF$lUzPy9#YnrtYvA7j5RU+o"
    "4K*V_A!v2m(4!N(iIxZaD7qJpz@E@%46UB9WRDnd0D$EoiP`8uHZ>AYem~wSaG8|2iKJpw$O#PWdzldqBX$0X$;p`MsJ0rLA+^yG~Gm2QAJiEE8kY!"
    "4b6$hK7w93E8kk!gzM~GE1|jM+i!5?fz8dOOE!hr%2Uj^)=|F<7Wj3Y^V*(3HIZOe&ML0R2Ih`-)y-FU0)EpVpa9U^QsBgOwx&@vbq8N`>0wvfBRh9"
    "Um5jM^?HQhcDs-$3EvQb?GHn+)dkNLG+aBFNEsJH>Y*4C`_B_Vt#&5bRj8<>^f*_jPH!X{asM)AegS<T|aXa;IbYbxkSxi{vx`b5fCqc+gxcNRlmoD"
    "@klEs8qZHP;R2qN*8d--!8mHzBU-j8C;lMg;8i1KGn{hAec-9Zf8E)|DYtyd>&enpul?f8oORe8*_J|P8>*KfXFq0YSYTOlWY<5eMd&K=Y`gdFA$!T"
    "1wW0b`yq^^zcxeiSsX+z_9X3-9n}{vPRn<tfKr^}llJHyyPOX64Hs@LqZHo@eK+Jd<3|%7OWzXZX>6+y0(U+qp|-q!O>T-}>+kx4n7o+B6(qTDEL)e"
    "KhA1xUhBWLhtzZEc~~u<3FK*{)$CHLPA19LPA19LPA3N_YrQ=%};~@X<%jL%uk&Il7_&k^R-9=uGRR-!b?Ep4a_x~>mm)9-uiiw22Ae=5cY4}ve2*}"
    "v;^1a+#5a+X_!kI=xqglNJBhGof*==t{+jTaZ|OW28PSBk==ywGm{3@#&bM@Khglr8PX8hev8a2@>WdD5`r5f4H3=DRf)l-s%#4k`(uZ8@<o10!#7^"
    "#UYj(GM>LKq)huJBu^blUqp&4Dq#+T8{fIPtCelFtoQNX+3rIuGmG?w!f21LM4rv(sf>g+ur%(Q19%;x2@CA_uL>drjK%@Z)2?+@a2?+@a2?+@aX|C"
    "u=I@y_i_B5o=-_vm6a-cm8nj0bwnmj*y8cO|7Pr7M%Jb;Hj(4Gds4KTg^^Vrj{aMIv4L&#@=K?TJNB@H|G{8#R2=-bGZ2Hw*^UE*AO8roDDUXgdl_-"
    "EeJuy~_l)g({I@9-iGb$~Q1-AwOkxc5m{-p+1X<Flt>bUz`&%q6S$hnBT^lLl_%5<%jp>}e=>CTo~I4WjmOLPnV%|H8saLs+p>osH{D3Y%TqJcj4&X"
    "&Bo9_cTauow{DquxNrN4L|=ASN4x24R>BAY1rjU8qWSxNyA}TOlal0#I(<KPs6vbk2DNk{YUI+_>KQP4GSj?f%i0!pP4i~Bo%p+hOZ;ifJg&^7Kk(;"
    "At50lAt50lAt50l{U?zI12a7-+jW7FcL+T_Dcien(-$7`4VOKaxzm%}7hGfVB@OOEP-&$bWWY3@F*ldF4-9~(I56fLwgm9d8T}V9LlL+XfXG`j&m1>"
    "^JF>HUU#{7gv3Sh)9SmSTH|%E$V7=MkDY-ri3~FxoZ;t7#0n86iE!5mY8s@INtjd=(c+8E(0PrxR!DBwLHc;D50Sa2Pd-;Ca9$e9oX$saBY06^;w{f"
    "MS&Xt4=Ggp4?m0)e5z7W?Jm9#?A5JQr@Sj<+rWJ7qxB4rwGsIoRlM|N>zB#YL7$h)GlJFKKtorN1JN?Kq+)H(vA`!f$=rsC~Wn6_ZuZ7I~Fc#>_?(F"
    ")8|vS>B#s5DpL+Jfe#iZv&ALQ&s(U|w<jUR+yP+JNZ``c^8bJA^S$zr+QZe(!pA(|Va2H&$Egp@($zFi(tGD@QhkRrkba;QG>%c39wdjPn&#6W8viz"
    "TsMy;adC1mW206E}t<Et!PWkVd=^=rLjXhxH00c)r1tYR2@3UGL&iyFk^X5xAL!)x%8)hqC9Mrc|_%6MG9jc)3YA5q^4mYtgMYPH&nO^k}gOA%9m}%"
    "EoBw0xYp6X3X+DHOOHm&p?OG|GeyJFmKdvC=Bp@kbLBIyvGgVSBFs=yznC`v)!(mWZmn(_3@dgfWa0X<l2%v{w~tVdG8Ru=rB*(AGp2RyIh#P4^J8`"
    "%kD^zOIZE1>;~Lw*M%B%C@dSe2HQac*?fKTe6;#_7Er+B*a{n`28EkuG=T51LF;}cP%M)Uj@`-(+rOk;sOxp!*!-VqMZI2q7mPsSpjw;ldr+zHtsCR"
    "!$7%jTxkr+Yr$a#58c<ZtFq%4r0C-48NFbWp<BX>)MA<o(44C)t)I3oS<_k@vxTONrOMlU@lj|pu)o|pzVJ0$LYMnFG`J1{Gggtt(S%6^L!L?-Qe+*"
    "ODkn3l&zv>sI@WS;#6WxnGnmwD9iIYn$3FsFXg2_uvCJ|%FOFaMfU7}_+Gm}Y#7GEbX&(`62mZD^kNH;{$zd~BY1=F2|j#MlLyD5CX{Dlzv#Qp8T&{"
    "gjCIh#bD8l!mp=z#R%AcJjWbT`L!@eo9I(=GkX|F68jHJsK+{hR?~US9KyOT?<y8e&k!i$T{X&0KPEhQGGLVs_m1igzT#yirDJi&$(AVa>2FoTwinH"
    "#P_9q#ys=*PlOx+Fppj`1KNHfDGk2d#2sInxALst2WWfR<@W_qe%t;xaEGVu#Mm7&5o4Zm{AEGZ4YqxF|Nd-j1YAZ>opOByFHB+V#0l@hGS5fjCr?r"
    "z9XK%m4p{i~M=jiZ_#a|^`t;{zKEB{}T(9|mOWV<3u}DZrNJvOXNJvOXNJ#%a!fc*Q+AE<4^L?^%-BC7^I$ykFfvGb+zz9aqxyJcnzYZXXTpth2R2I"
    "N|{pLVG!FDau05&#UFKK{S!f)6=_nd}L5BtH?CS0R;ffg_GrnW%lg#pZOJMbCI_47yrW`<u6-8|C3%F1_d#`tv75U}mnCJkXtL-8rWhLUWnV$~E+C>"
    "`0$7edkyVk*ti;5tWj7f786$wwqt3P}UIVN4N^TN=$(FkF_8>?No>N~^mf>W5SbxS_1P4Hjfew^NVuB@JoRqqttA!BSMxife2=tKzmjM(_pQ6NJ(od"
    "DkzZzEuWR)8<dU=pqe~i;l<?OysTHa4*5fEaj_qhE{fgZ3XVgn`j&1tF9e+hdYPk5`)e4*%lb~OGoyDl~>H(9c-=5(E-xXMTh+_{Nh?+zoV|cm)$t3"
    "jK|IOhElpEV|xh!Wj?V7HxxJrf%#@IJ&7kd_fV9_JU%JdSefteHm`i<wP16F#)uh;oBN@8?5pqcB-g+k)vZg}4Z}(`ZmcM3bbUScfYD7pq#+5I`y&n"
    "U2fjxT{zwD;ay_IWs&7UrXUyYneS{!BGigXY{H!3#A8CMZu4hOCw{J!!fuw=@Miz%B?|9UeIy0m}10(N+kcQObKNCb=2WcS2pYkRRDTiMd-e}|v%&7"
    "$)QYC60qaLN+{)Ee%Aq{zR!v2*Hd58VkXMZeWL(;(Qo03T&Y0v}slC<;D`R1gLxff};{R97`0c@!7G8Zg=Rw`i3GbVpHk2K`L(M^anAku(H10oGbNJ"
    "vOXNJvOXNJvOX|CXe|Vx0f}c3pux?9cNJ`yYQYP_k_flsa2M>TCqbwqbtQuk}M3%;g@^;QQwKxu+F)?wET{1CySYfNJ3aNCOzP<Tvc!zH6ajKg`=<*"
    "zdc*o7xuz+SA|&V1DrEg7-9dwvzY)g`o0k&=;ehwwHpo=gk8nfk{KawtFy#-?o>O8fsa2W=E%L(?vK*ho{EOm2Z8($~6_W;96VL5Dfc8BpI#3>{Wdm"
    "IV~GyD%@0Otfa&Ki5WtG8H(B_LL7BT23%KM*H4H2b&L66BG9AHW2WMR=P+%-mP7MMLt%L*uCey5i@)VQf-mS=!HaW6-WKO#Oz#+`&uNf+<8}9&>pON"
    "yy-0&<?L|Nu%GU1-tz4w`ioA)|5q|u&BX4&5dPQ8Yp(@J?!+zQ50lt7TKXGrcu}tH@jb-jV4bT4!kcP@78v^ZV=;ySqm8)3BYD2lJCDV{JtlEnk9L>"
    "vcjcsfzJf}hO;ImOmXwE9G&Mv?;1;t&^obMbU;;FX(^v^7fqp*qkA?aQY&0~J~5jQq4X|Pl**$`r@Of})UqK2jPZjQQc0<8Sl-EPt_{e@&m8g`#xNJ"
    "Ga8>QznbQt$o}j}Y{&<Eq`HVSFQ|FIcjA4rz$)nUu=BNW<oP0BNY$b~?1I#fLPs4-=~EAPwyHqY8D>zNh$H^`7VEk%lx#8V-0!!;)!POo($fCDQ~*L"
    "*llF1ko<iZ~;c%iD~p{1-qY}Pa1v_h&0Up+<)W^F^5;=z5E5KSLB_1=q<sGlZGjIY<TNIRbt+QpNQD%ZI63M!(|`Rus;xKIQ^DuPXl+!BxuQr<aByB"
    "$BswlnP>PV4O7a5jC1b_Bh`Dp;~@<f!OCZ7(!lW|4dc&ylZLdzFA5|1KBOU?KEQg%<MT<wCxJ-AouvP^XMXJ4_LX=0kcM+V|2#;;!Xs~(Q~wu`hBId"
    "nX+Wd_2?+@a2?+@a2?+@a>3>fwy}#*6c9IN91JjdoeWxcq_q_YlIn$GvO%Zb=Z?o%t^>e2u)i!?W^rXC8-)#kZ0(j_*{tGl|F!&)2z#KPZFJOAop{W"
    "4o3=Z)}0kX5_Ef5}j;Ln^sr@^23i8Bi|pL<S&XXOpe{--Ae*{XfdY4F`j;<xSQ0BtuoT)4qs+k-3WvrNI-;=GdBWxKht;-2+HY>=(t$A1ad73u7_p|"
    "q$0PEU#@NuDIAq;YUlL{+~c88<Z=s%7H`xRRLOExcIVTv^s0R@N1tj+<%=8el=(IYGo?mg;-HiCHSPAH?(}Hy?rLG|2W{h>pcf<((^VN0qr0*A+J`R"
    ";)e46H1odO2h=&8_qpK{abMrW++*-3{FpyJ^waO98^%dWF4pFW?4KiuYw-3@fn^Nv)2x;4sTc%my8>#3Z1YZTC$NJi<!$;@4-wZEkl^DaA<wP2PBVR"
    "%)_d?<1>N{HQ5g7$X>2QvUoFPZmr#QEZAI~W5Uffr7g;jD0BHQKIRF73hVmTN7O8pCo$%+eYfypFh^r$S9oQQDwSodGgP`-vVkg?E0;{*=JK*eOjq1"
    "B6bGg!$shkgbPO~Psc1{iW$7!lrL=j^M#|h)|D!*%j1?LiW~!|2pv^xZiEEhK>+2SWmA0ufaAS2rBP>X|CJ4&BV)qR7qq}4n(--eL4yGp&ipi@{v^i"
    "E>-O!0^3kTQ6ZM&Z*kgVLpl~F4{{SdA#=o`k2#l0)w^rYBFzsHS%ZIA5QFI6(;%5}H%1k|_a#-m|X-ITef?ZU;Y2?b^<o7jaJi<$=gwVgYBR4(DP9+"
    "byro_$-$Nt${~6dAqhiaaK|?}#EMylpBj0gmxWo&CP6AXxsOj33f;G&!C6Mve)~JocK9!&z}zDdR4?EEk8i&LpLpNKz7>a`3xC`VQ{U3ArS^buum?|"
    "JS6DowDy4VH7MxjT~3RMzkDJ#%JICp@^My_y;bJsQzgsZJrIyC*6+{to??JAKH90G1c}1$~^1R`yzJa$~!3YrKc$KmSc&jx<7y{eE+j955_$EHB!i7"
    "%=s%HkO?AMk0{l;uYi|3`HF}G3z7ZDl(Cd~e1Z<_P)MD6-eoRc|A>som}?&Rt2lxK%=u$iWrEP=>7+C>Sb65mt3vuw(H?VffP>e{xy#PWB@r!0mFoQ"
    "a!7hl&*Ig@*?4NO&YoPhG+g!5#6&aT?&%6C^E_2?{1-k8NU_(WC+T@G#+73^TV9cYJPRnE1pzWFW0yc5r1yR)8wtq|&n6~pL9s~<?o2Q@qrI16nebA"
    "@v$;<)+wSDy9!5nNHTvnVvpM#AZKAcT|$`n?fKJC9SapnwFIC3OFVIhxNaqip=nJ=Ue@KGyoaOIzi`HFw3`9Hty=&x8LBqSsxBqSsxBqSuHe;;8ExT"
    "hg+UPAA8fYF0r43Ii&O#xD8eSzx$0zA(&KkU~V=D+LS3L@`p5Rz+r-(0_KS0JEZ4^$|1jZnH?(hzun(Vhbf4EyOtgT#N%0Hd3h3<feU4q$#{dco#!X"
    "cgGHkY}7n8ZZlZX}P{*m26eu1!=)U4cA2)AW#TczypznQ0G8mYKXBSLoZ)-j3<(<nC1(DZ1u1GKEzU$m5UpS%A4Vy1}P*B#f<}-I8CeMak#ZrUk1Zv"
    "`Pd;sh+C>k8`;j~$~fFqQ%sWv`N%##A2V0o@ib;CyLB4Vm25qnL6Sr?lRC3Xof;jkEod2x-|+-N#EkABBs6Kz7M9mi-ztm2(ZmEHeeS1R35>j>dZuJ"
    "@Ch}Hoewg56w(9ZCVYU77X<m_c&sx6h+N2?(d0dqcY;k59Vc0JlKSHhCQayENu)QHGA2(N*xk$sy?_P^E6gVq7*iFk7aV(2dR}2e^<p&7?IHzF)ZYe"
    "LV#&iY!tKk46+5O*$qRqpbM&lEMO?5eDXf9td$>#@IYk&B=U|U_ThWbzH7t!WF`RlbvgQKCohut_vwcT86r^%0E`~cMwQ`x@rn6YSJ1Ewq5Hkm>-k?"
    "Tbo3d&kWagAeOW5S^q37%wpXS9MQ4H|pjIQ4zMcsccQ2_8clqWjNDrHpy}&aV<Y%v!bnU})7Mb*6XQR}so<lZL2){R$~04H?J2Bjh9=e$ACSGo&FC<"
    "kSpl;4M8R6GPHa2uMTfzOM=+Y0@xs(M1{zaIDhaZ_P`c1CoaHbH5XE{E-HDNQ779z3M6N$UE)C&)t#tf=L5+*(nhAA5p6HfHWlTd(O3ThBRn=NrPzB"
    "eKLYE&%g86?y!I9Ntqau2I|LJ5|&DtN6sM)*>l4Ff#dQRnlwB>c_bcs*<<b|4f(#LLA?5#-k2lj?61XaXwDs=))Cq=lavO*Nb=ri1anuO^GN{GkbdP"
    "OVWeNu@b@{S;Q=4gaQf%MNJJVCX+Wd_2?+@a2?+@a2?+@a328y3!4BS;o}=-_14RKQ>3rkc3w?jP*6!Zekn4vu==_idOO@xq0AI|pV^5%D+ZLbzj(m"
    "Xm{q>WEK<6~<*}veh-{K(+zD*n&4PdShggK^W7rLi`9$E#>eTP;xwt&7^=930TEoi&O4{6vEsO<p(Pa#;0EkN5#N=%KcJhQbcZtGPZU(hzjix0BZga"
    "6oE(1Pn64Fd@vbrzFkv@)pFxpZ@6`!<;Zx3=m^>9BvzIf9QFidt5L6gDL3aD7?b5?J6j^zq{{bJe52rM~ccPGS0zy{9v2(s0q0x8s(gif&wE?^>na^"
    "DMy=4s7D7f*g$(9>w!*4U4IVE?q@qju(FACJl>cq%tP*j@t?j46s(Nzb&+?SDnp7-bCk0A`Y`utho&{m9#GN7kP6!HY-#i7H7HvhW(0(lYBmAsXFzQ"
    "U|U_57B^M7NQ3O9cX^^~?rG?ZY~LbRvMf$b5#5rtXF=Fsx_l>YC}<eMwT`75XwvZ1t5GswzLHf^mu<(j#YOGVoZq~RuL`o(enR~W78f>P#?r1~XfAz"
    "+<cWg{>jRkEYL=`Ganz(5aD8cgzpL%Ngo^6;{!5s#XmB&8E801m3P^);`W`oFaFn$!$2E?zZHY&|NAM&o_fTJ2NE-6(%hpgop+oB+n}~hv1s7@H_Fs"
    ";TWy}+HJW23^tW|qXhgSE1Q^4JA7c5@QQ+*m~*at|%0huas?~{CP!Xbt<9CncgIKU|N#EUKp!0n%vNdRfcC;+4Zo(sTPen~0k4qbAQ20fS|<c~CHe("
    "y^f#!f0?!M1|<w9~&8MkXD3aUN-)F~<}`8ouKld8f|)!X0_fB@JKyw8%Sp=?M__gFOw8lala++rBCEkOr0CZ3S~kL*A8N0n%^<g#EK}NoezQays18k"
    "bK+If~Y88(g06{_FDPCad|8x4LNs$Gc69j<RJ~SF4B<aG8ef?!<$ks(vW@PXCg=%<lKRia!E+*Y;t-&Z2N6rn@<`7?P*BAN_}bll7=~eXU&&<NW=LL"
    "J|EJMy|C1I6(SAu3TMwE(tt<<5)u*;5)u*;5)u*;(tn6t(~~kmI-TRXzykxA=}AoCrq_Pt9WFBkR$jjU0<N*R(r!FQ?_CILYWJR=<Yf-dX<()&d71A"
    "&62L=e@Lyo|G{6}`-sWxIVZZmwHG#0-kNM<m0CNV1_$zp(CwV<;^#=duuIWjB%+KGxP;-sZmGjS8`Ar?&U@M8<H9g6zB?S#&dQy&SdXm>2Teb&kyE#"
    "DH%_T0};IHk$<@H&{U`<I*p>*T`HzuZUJ0S^jw7x_J>q_!1xS_&c4F(vAz@7$iP<d<bMt04xJc(s)(U!|rPIASueYf&ra8p%rb9m*FxD?#dWUGdSnC"
    "=bKqil_5UktL=uD=yCR^2k03eIUzP2CqI!ORs+qj*7$u?W|dRkbVDUE~R4Cyo;0pu(2vhgkYDM=55iXz7L1laz1#g(nOuYV2CWX}whz&$6^=%b<sB`"
    "AMEA$kDiXJfeA(Dgie&*lJ-xGPH{?!K^i-J1|Q{(^5=d(ziPCFC>ppO}fp)YX?-RAtq<KSvG!{D~ajf319A}$q>6UU4vU2?RBb;DRaedzyPD-#zkw`"
    "b))hG##}nMizmSf+X|Z^Y6ca_R7>(p=#~s@rwW#u&SBhASy+SV%bI)P^d!}HejP0a=3}8%ixRVf4Yj!iw0Yllz9h)r{FT24Tk3L+n5C|)i8lX;Bm_a"
    "l&P8kenin)zc7#`S$ED)tMr#dizL;t|X02Vf2eVYR_hE*Lb$j3;5ees?h!Vk-W5u;qt(dNK(P-TEhk1P2t!JZSf@}?k?xFszV=-nb?;1-0cgUW8lPi"
    "I3k6LtCs$k4j8?N#ML5_xrJ>iW*@yT9oAKk%=#mtpMw@^Rq^-KJ<ofw~$3pp(Z<;qMj5-0WCdty%1^4k?L+@3>9F^Ig?@XhrZr(YJ)1>wpsfaysGQZ"
    "lG-WNB#D$)AWgoRJGEIkDnlxgfNCHYtVr1sNNfapITYj?0SJ=%up?m^!Ns?~<a3)C127BjKYWmmO2Zg2+2A?~CxD;UBxqqnAu6CE;z8@oJd2r_X%PZ"
    "NA}I5cVHROeuVhGS9j9|HKiTu}dl$Z{(s}6xueEm~8nK*z7R%0`TxL&wGs&vKe#1>WAcfcFUwP&hjD|8<u|d9WfggqLxgnV&Ka4pOBL9^w}3&=Au<s"
    "z_tRnx#3H{mxOc1E~{jMi3er;(6-s6)I!jb><jOR*w8#`>5MW4nu9~Ky;jZ}zeg@)w@xYJ3||H>_sp+dE05|srjkH&1K>D}dF-Zd$fFo@{rzMNG?(+"
    "o?*(l?o|H=c&m=Z1>&)9ObFgyST<dEdy>v<eNkd%jSHM9OQ?H9$g(Z{jw*MbhVA?KN0~Y8p&%W{-5u0xN@CEO-ryhC!)7n0A=ui$e3NB+8E@We)M~="
    "8YWeVdULuLxYp2BhvtB?4(BVb|9qr3_LbBr$J4(KuZ`Iukl%KuU3IsZEIe}3E1U$IC?NJvOXNJvOXNJvQkKEeu&^TU2)nfLT0uhjX8rvs$UT4R9J8E"
    "lV$=PcuS)_J4>HyGUq7c&K0t@rdKFLU1kM&2*i5h(Jma4qI~NrP*8(n2stps=4g7nwe$f_c>F$^hm7jQBM_c5<QSdWQ=I;Q3~sM}gz0F{|BmLbo?*s"
    "CUyKKq;<+G(eW%w_qxEk5KZ{_Rz*9NogU*s&uV<^$D(6vG%lpA7pnv`+kVIIx7n|loZs*!_=9&h=R&ndN**I*2?2?TZfj8)n#Lc!Stl+f?7_?I;9e~"
    "I1A{=Te)JAPXt-(E_@BMRNXR(87pr-LcK5|iXjcGvKEaN*A>@v$M1fMAf)T22oWR=xW1&gg8Eiz8-&x76fgarE21Os#m8iFugH7r!vulZ>-yJ)H;u<"
    "7GLg4<cn1-4ZPF0Yx=N)Ev9_h@VAwBPd4eyXUhcNDAqB1JIk=_XQBQ~c5OV}34Xs5@?3Oi(IF_v=zW^2#6UPVvwdlpGaa(m^DW)%8Gz#}LsJ{FvZ9W"
    "#>vLa3$Y;k5Ap}Au9aRCuzYrOB>U`JDS9%iYjYNgG8bxqPx*j&@eZkkZ4aI4c=LAQNk67J2|I)j<Z`_^KHvMq<xz*Z9V*)K(jY0^+qTi1$fi+a{1&b"
    "&!*rJHA>WRNsa|JF4Ob{>o-gFOulY2XfCl*TgV3AcTn&!v7dtk@G)KNz3lMH-fE<4Lbg8lw7dQ^ayw4#<_6$G<P)B+vZZojQ9+0~}zKarz}!>dYHF3"
    "8p6<NXaPuh?It=?R!cX2}uKQ>;btDk_H=yyi+INoKG5l8-O%qUinzW_D33W$T^Ysm%StJjI-~EI5$WdxFcueVwyC3oqD;+M_+QSoFNU`zmbv%ChQk3"
    "zvPWMba(#9MH+a+XMwq!G^ByO0CPwKJg31c>>oNSm(Zl)2{I-;dHOB4xra39NFU4*v+fC5G-Iy4`X?7@;0<4*%mHaI12&O%^!r{bXD|obA8E*X5S%*"
    "ghcx7V?A!KL_j|WJ^TIFOZAYX5kp@H>kdTm&kdTm&kdTm&kdUsIG+12Ilf3ixQqKS*-;n%;mjb=N-4ZBo2XAfHf>Q(XEb~c&-sBqN<4qds+y@3|e9i"
    "YAUMOh*gP1U5`9erT(dS1RZ0^)P&nMHrX<}U<^Wp&J$4@WV+%vQa9FO6>r=bV*1(F6Ipb%8#q&~_99nUviA89ZIA`KQWw8|7{D@k#Qxrvo)Hg&4D-o"
    "+CLI@fUHgY3@d$>1Eb6--Ym?@t8NlO!Y=6&F<5*0(9DbC*ocvUTPc(P97kI|x3mE2<m|DQ->FV8)ud9$4Tv4HI!emfA=DNPXdVox+S&2hUNiM5NcA2"
    "1{{iH?ApY7*E*$9fBtu-^Gm!Dr%kmBA)N4?8c0xJ>zh6lj8NiaK$k4j_x}pl`@gH`qn4;Jj_<JY<p<KusV~8yaoN6d8!~=?buGtTGg`5U*yeMv_q~4"
    "v2~<qVA!u*e?>rGmYVICLke5cyhwxGO&S7({jG&fkzG6FR7*PY9Iz0#=}v;cOl7?{<NCs?K}=WFyB0?Gs^{O~fFQnUj8*E)w&J?-!e(eLXdUOvgKQ1"
    "=Q{Rad1+|#Ds;!?k{~g>=;q3Nn4t8@)gcLNS>M%oP-C}y>O@n*|<#F>#%v7>uBc?Cgc_JMEo`efuiFA>Mf{LaUxTdgwOY-bbi0IgxXCqZKY0wn*PGF"
    "|;{xzv2$&Z#j{g#U~@P_Y`N*MFx1K;IGQ{CM>71pp+?L`{IBip%h4{7N0OB(w2C}TOz`{l~Sy-)MGNymQXN}ajg2VA59PEX1>`-&@d=Jp+v#)LTcr("
    "~9VNJ>K!w?8b1W{;c)q~SpqX|TWp9FD#rnwvTs|2UU4#L=W7{o=<$PRgmDeJW{K`<!>=op$<nfk?ymKb15rI|<Hdm{i4Eo*`qyk`BHgigJ;LW7kC*v"
    "{&AuNrRj_1ZD`e&L-2OA?4sV1W|KH0~}zKdXNeG&$vi~_F*t}XzC3QX_#@D)1(35ADT35_@*~$$iMR=mpN}4I1#%21Uw!?5}tba`A;JaQ9~Zm@K6BK"
    "kT<98>%Qbe8t(Yh=Rq1SUPPqfvzo6!qydozBqSsxBqSsxBqSsxr2iPPbRgM=)01>Lt_!9Erxh^MlRSl+-u{j2BUVn1cL4{}ll&H#0|OvXU>?=p?Ml?"
    "?4Hb;JrP6155_1O_VC2_BXY^lS&S}7Nwe!qzLyl{_k=LU@IPVqqGj|+26~H`SdyN7sJ7?YkZ@Oite{+Zj{F>i>_d?Af;h?7{`L2A)QebXy(<M(KsHn"
    "*^J<0cu?YjfD-5j9pR<M=CT<X8=!R7Uth7e6@rb9M%ge!?1+7AX8b=~!&5M5cek!7qhmcs!?GB`b{qP=4+yKcEGfo1K=E0(XC1*3xY@Fcjg+FBn`vr"
    "L(Y+ZUP2=tAFi>QRo?qhAfOJC|?9%=N1drorh+=bz?CF;ivLQdU8o&VlPIik!;zckqPLO&6&<irUtnXBjHZg_yafx<f_XAymFYy@H@3XVVH!>uzZr%"
    "i8HOm#sL<6JZ6-EraZ?ZOS;@(q^il%~#G4V$4?8wHdQk*Y;!j^2X7`zmYsbdG4u5+B~9uSeYDR?nu_lR!mcO4DO@MZB4_wLkrqda&TLVsZ#ZSU|Yc-"
    ";I@LM=9Qd=l`=JBE*;v(6JtePmRdjo5~)H?fva#ERj}4I_TlC#YXxqotm=pd)05)fCc(A>$~>&5Pn{NQYR<IK=1ceTML`AaQ(q6Zw`OWFdrM(0G^ct"
    "`@ULZF+!S6tpi086?MAxo(gDzRTjR)9%v$5@#!R)#w!rC0$zOb#BY`W&itEdoFnwiHfBcR|d3?p}lhKkOn{&l+>fajMF-uL$QaC+H@!W5s#jx#B-BV"
    "IIW3JkG504*I(6a32i1yX0c&6>LO((e$z)9BO#<KEme{JWlI3eeA8u!VSSr^_Bax$-yl8ETBI{;}oq7;R<9En%M(+aZAyewwJf^g;iV0zNQl#D8pRD"
    "@)mcwNNiEW4zV3D!KJAVOOv6I04TA?Na+B@t0$S3s;jtB^!AAC6O7-Xq1~sRy1BM#4u$EuB`yu$>2$ahfMdNqE|+AG<uFd#9D+@MgDp=FIn81<}T@%"
    "6Xwp2a{4up7}%`l6T+7l8DIR+f`Cx<bqrXP7+8d`Uxou&6oxuxv#nAb(pui%>}C;kn@3geBmpkJS6kXTN1`x0?qY*C1b)fXJ2ryeC(o(V9ZVT{46Gn"
    "Lz&BjtL~Q*q0L8<QmLP9>Q!BNPYhPBjE!14tEA20Y0YVXG{8skS3OLbH%}^6_Lr!an|b9ESKFiePN?XWn*p@QJnlA^ZGKD<$(UQeN>w={w}ZAnLYcQ"
    "rC8bcm%4H#WcmEZb-{HM-6FH~tlS;bn+V6m~AZA_@bLO`FV=ysm=6UzZ*MbFl%=7Q17D%^!_`G-9(<i?p{FJs2A3mIkjlj$8w`X7@M~}KbWeQ{G&Si"
    "QPmU#-}7cNjAO-|0cWBmO2%<Fj+Qy9H;DRY75(BtzlzkK;~GlwntSDF7Ov>p8wi-d%PgoK2IgoK2Ig!JzttkCEup|1dY8gg7m4tqt#&pa0>*){}7oe"
    "f}SzrFxG%I+uZ_e@V>B5!+x&-5hbj)PMHJdAe#g&<3{YcbbL8sIDS8}=WXUTD}4gLry+lJ7d!ZVF%yz=&V-ljjy_4%dO{Amy?8JZkYERj@hSn;n>56"
    "*svjDrw9<cWm1gh~pFoA`Rv4s-L!pHY`p~3pG}!Y2>R<amC6_R|G_mqh;n>q2}7mOqQX{Tn(lt@f9HPhophiyg?SvviIZ_(c$vgBu|8!tF2X>_ALqp"
    "Ztt|wsk3VJDFH9Y*0}rbAZzXNy_l(X#a_ylAL&IJ%G&ZZxURIg6;4l*ZM{GUgNoYLonz@sttHfdQr!bjgjW27jF!-mckhhMJMzByVS<m@>zkKHbZk_"
    "rnaDe4Vv>-23TbFtr&Nd77A0$8*e_dgf-k@<wcUF{i#t=YaBHKviY5&|11k?0_7`?oYuPR9<?$?APp$(N6caOGdQx@WQruc&Ey8srmHja6SN`CGNGT"
    ")@5p8SZ;)88%nKb55uD?jN-QIlLgCT_-S=pG)S=tEARqtJsG!%DMv~XJ2E0wst!(2+YWbFw)fmv&Z_fjiw?!$~#<GbLVhQtSdz>cL!Ls?TrEv74L9Z"
    "x#_Q-UkscQ2Tp<Xmx_`cgFYW9I6nrQk&9XvMeQakZU0bWs|^m?s|kHlG{ha1PxP(XuiwfoZ#R?Xl?CYm<hk{yoYVPUAj>GW*mkB6jMT4_v7;chO-NX"
    "~-f;5hv@kn=}xEC#9kg=fRYW>i0-RNcz5~MI1;P_$$9C7eLZb3i9@h6TcF(=cLZ&cLR`y?7Kb|v;C2VJYUivSo4I8&qUstXMZhX-ymt=4xN;V*^LL4"
    "@s6)icO)PDmMC%#Y0&<Wl!Rx_ddx@8dz<Ud{V*mRk_O(;DVZp=i6#wHOOAX4n$x5q2Ab!A=}8P};Er6Divekfv%$R?XWn;*{T|X_1S6;z%n`fpL3xx"
    "H=J>+<(lAIGi1Dk`$^mI8B*Ds0yaCL8NP__$F71aj<URpf;*T_Z<VzY>-{;L(a_;!0n2ksSA`OT%AR!?kAt50lAt50lAt5b{G+5`ozuiR|H16F9OjP"
    "{Jn}N12SOP`fC9XXZc;0-{fEnO?AEQs??PvrC2I#!;1%1bnV}VFRVF1!#tpkgxTmWg9Gr-7;G)yfx><8=Bn&vI=rp?;|m>UC;hEwMkY)-WVqlZ>m=k"
    "000tnjpEAD|Fa2Bul%nB0eWdy$6Sf!ZE`Gz8hJTqBhHw!Nst)Et~^(Y33#-oq0J7jKPL2icovzZ0Be(Kq4R0>|PcF!)D8l9B45s?M(UQC+)ba+ZB@F"
    "8v06)%wc>AJ-NZ4uzI3O3247O*NgcAZVN5#RXX#_C1JMYE~S^Om$ml@<@`;VMqgRE-C23HHD=^iAP@Mb49C;MyZ2}J2qWn<vR*GFk^Y$AQ;`mmA^wq"
    "#lpxty8nzcmWjL*c7Kh}#jG{W>%v-A$7M2+w{YY(Fa@fidn;zEtsnFkc}Mo_mdiu!JxO^m>{o5MU%<mmRUNxSi@TCDyhy`OuT2`-EwxeIx5;HJdr!6"
    "%7UFNYpU=Y#r8TQ@U132lt}Ut<Nr49+yhF0%F>_VbQdW6umI>F_*c+g^uyZY67G!U_?E&0WXRpMp4fS30o`w$qX($O`9#q)YH4;+Pl9G>^8fv=emA8"
    "%)a?Daav>!8-HLu2um1_=X0l<^=*lQ8=%CUl~x^YZf(y=z}+<W{e>4670U}Dya<G8k@b&R@q(eiZajwrCFfhG;a=zUTVW1c$oiXe*m%`mYqymcZj(T"
    "g-}JRT*(%++n{a8n@C(6>t&%W2#zS0?SFzIZ98-H|u9>yV2yWPs^OS?6AHrOse_k|e}=AT_h<ccdaDar+kq(VU@+Dmk(8Q5R__0+Dz6?62m9{gyxZk"
    "cP;m$Kqnx&O^$$jN3mHanjEGbRKEQ1!H`?NW<E1dWZe#r{5KE=*WB2moyxE;ZsS&;H)erqVa$--tkpZ9-6rKSz#0%#4iTtG%%#Wv#nqrX?WR18n^?q"
    "GD&FD;p8;9n<HiKlY%H0X*lj84RCr=+QDaCG=n>Q36O?qWt{n&;7p5C9@5Z%N+pJEH$l?iF_&(9)O$~Z=`qqp8hE2u<f72l>7-OU*aeY3^QzE88eAJ"
    "H^x#D3G=HSwsQ{!wOZt+A4Uc&5X~?<n<3Ob0yNEP=y7}1WN*c2Mb>`>KXCcyngoK2IgoK2IgoK2Igmm3P)05EjBs4t<O;1A8lhE`eG(8DTPeOYd(4G"
    "b)BqSsxBqSsxBqSsxq#GBSo`j|+q3KCzdJ>wRgr+B<=}BmM5+V(VG$0`%At50lAt50lAt51s7Se#GC!y&{XnGQwo`j|+q3KCzdJ>wRgr+B<=}AaPNJ"
    "vOXNJvOXNJvOXH!7Ac6GYxwAPmlRU0_ZfoSqJ*C*^n-Zu<S7T_3r^Wp@G3)A%pYX?MQS{eF4oQHuvW)06VN3qh7DFg+>Llec^Bpx@c=$DE#?<j33$#"
    "`qZE7$2R_qk0BF*q`eO`#q1MrziO_KXEpIdA{x%1@Gxeo<|*+^l$E(p5({;t_K!st}(gCAkksJ=TT#;Tw6(8bjj29k~T0sDc3VS$#ci<{Q<hGv-mFr"
    "*=t-Ql>D_lxU3;v7osUov&xnq<BFxD$H4TYp3Rp-wdLtrma!(kSOumh$*GGtsG_5B1*d+sOwF?OW)~>doZ^Y3LkD<bmZ4f-&8}amP~(L|x+1!;bUz^"
    "qa&)em339adOkfsg*OqiRJ?RUtvQ@aTs&FyO(U50h>8s5(%8hsN1hQ>k;E93?+n4MQHdJe@xTU_(38p6rRDUC*MOaZ&^>Ad{KB<ajTkJBIue?AAF-L"
    "1<H>dZALWSFVb;Y##`a1~`W~;ATiCJq)yK#L*@sgyENFGmd&kr~XXwGg}u1E~EE>6_QCys-49H#EDHaS;?7WX7(;I?*cDKuC7l_UgMQFHY$r*W+;o-"
    "vmVALfbh;>G%McEf~R9c=5(vbhR}cp}VFU);$uRqKjzL$%#WPfz-UjFRA{s-oWTx@B?6A(lmHdfI$siZ2W*=vqD#Qq+@{gBNyN%ITGpB%i>F1DIoF1"
    "NNGT+EHZ!Ztv65ZI><EM+k%LEgch>wZ6O+GdH%aOrjpeOZfg@*iyK1tk_vlj~i+$y5e^}!6Q`XUx<=mHfP5U+)z{2NZnSk7;M4dDPH|JDwb+{)o@hL"
    "j8x8;$8EZw;8S0y_6c^+c11kXcE!%Sqa~QRx^fgZmfKtXwOz3Cgo22y-z8UOUwl`@&b{Z)G2zjJ=M^!$&V34DMAM--kUC4kv(Nlc%!UQwihE^5NYkO"
    "@jHVCCxZv#LuZY>4C8t#~;o3(Oys)OD2`Nn^8PC$(`TLmgsKE;$)1Og@Bb*20)Yjiqk4iuAtcU|26+Jkql&~B2DdKd`k}=`wCtr7YaC;6@ceu?X=xq"
    "g{AlmS>j2G%Wn3z)W)W^!;{QEwXgh%$Bg^{;R7}j(oA-VcBQWcyz{aq1zj=A;?QWU|M3s&AE<FgwMDC5iF9j9KG&>qo?k0>S3T=z#XJqd>WaOJ~*G<"
    "eL-7hji#ar)0uD_?oHj0kleNla}Zsg~qj`k6R_GFQe#4;)iSpt&AI_vr`S=EBtv$_cQcBCh;BQW>0c$8TaH=#}?QD(RJ5Nm3q~<uRA8y;m8@m=}Nb@"
    "5&HpE?W067$`NFm{Lbl>(D*)R|(zrXlmuOxdnU$8T07DBMPeRdlhlU?|`9I$6gY1Tx~z(Zu`fc-5jv(YwnkOwOxD9yPme6^KN^_(dR^*Yqx#m=+O*p"
    "3|{WMGaVnBo_2jY>M1P0c#-<ZQ(*2`0dnfGW5)s%7V@a^JMPF>*d5C+UAoq*T9EmbEB~wJ|NOS2zhaS)kdTm&kdTm&kdTo6eS{SnT!FZELSG3|=WK6"
    "+Ku5*j{{8|ZZ_HQ<!hY}$dyQirX@Ca?%!#9e98TZqNuE2VP6YC>2Z+3FU{3=e7uQP~;6?<$VLyFH#6rS;xSauRI+zpP-?A%!xv4yW`I$=#Z9D9^9&B"
    "gOSbZKfyaG&5D)3BC^7N{#4YbMV*`MOMV^<*3Ku=HdM;gG;DoeTlwujdBB&UZOYf?4x)u*{)<;@R(=}E1lr$SA&=@~3TxvnA(=ItcO6$MpvG%V*dZ<"
    "MK7j{e+2I@unb;)z+N8bd{7*A9goFB~wJ(sA_q%V2tvbKnqWt?Sr`nd;j%=7KlZD;d&I)|Qu#>&h*Sal4)-2>Gq|^MsHzuykd*0^C$p&_+*B`W+b+L"
    "z9NZ$7Kp8@>Xtrgy3Vg`tpH@?mY@M6M4t3zsM82NJEW((h$+ML6Hz@Uy_(lhy5!~@r9VFre<wuX>Vc%Zf(+)(WK!Wk|zvI8j89MmF$*{@_3fLKbs~E"
    "iizWd5HnX7_pmHA1_!PywRO@5AN-Q!$RKHm=-8-=53%>8YoWPv<DGDN(vm|VB}+20u!0VIH8hX=Gf7;7G?exgHGrX2O1z-YQ0!{^IWRq`zGVYut*z|"
    "Dj5Up`GQjktxbOTSLP?W`veuF+swL(9$tU07b7lJ;iImf%L04YdiCJpP7N>&gN%9~5JxU5m19#|>G=?!xJoHUI7jrZ<t%~T}qDb@tJX<cnJq_0&4be"
    "+>D<m918gkCPDPpIe{e>%B=5_9Mk%nxrtsu)o8u){!;q;{B4CmWqTyVyLuZcL2H1JnGAm>BU(C~MvkahAW;<;fzJg31QX~?<z?_#z;(m+p7@<iUk)s"
    "K6J{aNRJC1(324O5>=8hA^=^rVLU%J|}^|4$i`eBc|RNcvUvxJiTNeb1f-$R?JZ^)}a?{C+G=8VKr9BAPUSm1i9OI?UU>NkblJA`|xWMlQ%j?8XDix"
    "YC!vyrmOwx>w$N)I}Ohe<!70q#<_IRYeqIZhzp{3Ys+V$M28}AZe%pq#^70ORkkOqybD%@=F@>9|NaH_#q8&dXiV$SApqC9`oGWe<6-QqydozL>iEg"
    "kdTm&kdTm&kdTm&7DO6~tn=UBZm#j2p5%#&fBbf!Sltqc0)UzQ`eN#mU*Jm`z<~iq>-@;O2t?jFdiSx$%pEhQ14Z6Nfg*1w*dtN90MbBDPx?GagKK("
    "{*}bKMdDNbRfk;DT0P}N~7fc$M<1rlb_B3F&63<vAPp>L_K$|RJ8;bq<NQ1d7K-&xJ0p+O<(DuSoy)!u1me;J>dM{5P>faNU5M*y2J{6K}$*X5+3ym"
    "G_=}DZ#psKE>iKwpKQaQ^pkZp(IvTEIBg3r<vnR`Pk`s4F3M|W8ZEC@O`bK@~<L;oSnQq#T_Gu1EJrX@)MTlMhk5pghe#!V%rR_b0$Ptqiqp0xH%WM"
    "WWp=fELWUV)(*H&zrbg66Uh$w&nx4cviq-jR30o@e=7>ha~HVIA9*Sxn?DTrnG+fY}=xR$;cfie7(_w`+P*UqUVn`&FCo7Vt1bW#yW%(%!^0FVgU9K"
    "pFyt{di%Qz9Oo7k4(mL^k-RML4ET*d>*bZEm#Ko$I=#Am%!*=N|NkENE(7G7iAc5Q;WF<nu~h2@ufjFXU_rL+GZ)m3OdS~XwvXknl#jm_%jbG?QQN4"
    "DP5G5hgmzzTVX-ewVse+<{IZl>W9628D^|%SWA7e1svrYWQ3X~4UX!vrMRxFVkG144+W92yB=aE0@AP(*Orv_W0u;grI}!Wk^FTsQU*x_fBYV)kTK6"
    "V^`;;avpZWhhA-NtNM+g{v-MJBoSQT_+WfUWs&}U%CbDjaT$y~}>-^}n(?55m&b*G>T%;j`B!!XL=U;Urh`w1cJ?UU_rt=qMTyWC%M+H%w-cx`yJP0"
    "E1qlqcCAo9*U{^NOJzx6LZq#<f>QUyqZGA{Fuzlk^*r{DBP8boX+@)oT9hIiPXe&#nKPGtXCm6ShnUM657@2u(PKaDiNkw@(M14?x<^{9}<+rB1@nz"
    "N_DMH;>zfHa)=erz}l`+5DdGI6N$NK#tEM^sBvZhKM~=_U<II_!tjlhO}<-Ax*X&&kDbfKl;JNO?%w?CY+!M|<`(SilIXERVT#%{>aQJq-m<{KZ8Yh"
    "|$YnfYDT9D)kFe8Im#mf-CH2NW+{B6;Xpnl`)Vs<UJ0?D*4;f;0t&}>mKnT4R?L;Igp0Yt5^R=NyBnP8W3qfLPA19LPA19LPA19`d<`Fm*t7P^IaEA"
    "U*tY8AUD^$aMMR5^^rc$GZDyLpx?Idr$EQn`DXX~<(WqfEeDBuo@aWJyAWip0n?MRTve|-F5VfyTxSYk4z@GE(+^ycx93rVqaf_h^X%sEJPHt#;B-I"
    "cr!NIChhe|pf*w46{sM10b-}+mrgH=^zyFI1HHW7<=jrFKeA712640<5txwy_JHbAdJkJ5vo;%>MCx6|ATPFMzf(jb}X{hnv_K;F%swPxZm28r)Jjo"
    "NuR-7Y5K?U7iw}xpelk<X&by;?mdryOydR3J}oW}LiIF@}d)23W^o+p$IALWTy`r6!5j&p-N4lh}gZ-)i>$T30~<mhZ!huK@J`!I83#Rxc>I9mCw4<"
    "gjKq1x0I>~LlpsC)BERh#bP@#Q<8;)#MBtqmJP47FJX+}vQO0vjs$N|KBgV};GdOCsA3N|h}8Ko;$xSamxgpdN2)<_uhrD_I32c@FwjZF!6yU^IxEY"
    "i+H#zS7i|^fAff$shX}TLsP8&ed{tsBJ)<t5|)8TKUK{*wfHh*cVnds7__sJ97(Z^Z$d>lUj=VBApw-%H8Jj(P=`6m-Ocqa~jvl;)Csj>1Mhx1`4JI"
    "V`H$fCfml+*J!K2-V8p~$*36ISZ!{PXjraF47D#!%BRi8PxA#-ubk^c%a$c);3b3lB4|!s_`HDTSmg?18M|S%BA!*aJeU4@C@6CQW@|0)!!3>0TFmS"
    "$UYrbOA;rH(vgL5)cu}*d5;rth8`Zm?BzUS*KZufGmd45n+)!t#z%32d7H~WUPw{I&8bI5ldrnBDjCuT)FAxM)&{5vU?msGvXWFjV^C(=Py_co0(AW"
    "EGyKwxZoEKSpn@pK|`ya#+d3XLcCOo?DtU^Mx@0AN9oJUn^9h{zY9#8;K5Usdh2B!5Sq;>v*Okm|4e_aw0*?mGO6Rmnc&I@x+sgwIZBvWwh<zLc|is"
    "AJilZzr64=dv>e<a1>8Hb(|ap0r4eMc2yPW?f7oc`-%Y*@yL*IXXFMTe<7fH@r9ly%}|5nT|2=}BSEqw3_UCqIb`*4+EonDEHOr<GFv@I{#*%sCmK-"
    "24*ts<NiON8jOPuKf`yieSva6evEs{;)j0_J?FVEA#Z5654~?Jt-H{EB}Cu3C}wDLzlU5*(Djln48YLDhq|?qUCpk!lXL2outh3&;3*q5#4u25yM?F"
    "r4UCn9#O`_Z3P*JJ?0bl$q7!w5qVtGA4xSU_rlL(BIuR(Ou5W0AA#vfCx7T_N$m2giYUgs@{#w|ENCuX{eYYs=A2fi^pIpC%W&7bUTqiCZ3j*CYJ2}"
    "AX!`+qocUX1Ojz3Vi(<~4w(I`Sr|qKE4|}&=clUds?Wd@=FY{@8=F#tdTHD8t9?inW!Dac?tC`sN^t9_!rm*7T#caQYm6tA2g=5D86c+NR6<4lg{VU"
    "D0KQHskm;b|7{?9f?f5jppAt50lAt50lAt53C`v@yA%qI<CdQxyEIJ+S)-zO@5@wGsacOcT>H9e_d9%;b!de2D$OitYlUJyKNz^8E2$qNBI41pqVdx"
    "MKyTrX+Bbk+c2|FP2x4g0l5_w=b;jnAX@9}Qq`DhptK;m!q`V}=6X=}DePt=j_jG&nq4Nj$x(SmZuSgWjLw`*Qtx!0AbTNyD5y4L)rTt?fxl4>i;!Y"
    "vilXa3#u{zrZIjTXXZaFk@XxMzEnWw<Hc6F+fjGf~28&lT^)e3}w4A{n2Tjm}RWZFO6Jun?jD4PUwqZA#TG}J`b}r)~&-Vb>PkQb*0Pb=}F&wKO%u9"
    "4JGZ_`7B+fraJD{uK>~j@BknU!MgGs8_QU&ua5_LyZj?EN=lQ4o)g}rLAmJ>LV#Q9ZJq4iX}Ow-yrmoO<4G_}ebE4JuCccGi@YORH^~!2?Stw(81_q"
    "-pCm-Mp~f*7Rz9dsV_92s>9Ak%dy)r9!xF!wp{OUngx#_U43rwmw9<u@CwM~KSYv7lHr3==S-Ns<V*=GbzTzX2Bd1A2#};LLNWoAFO&XLN?-CH0)mg"
    "JHq+%pB120-^D5Xim$6!xGK+;e#Vy)tI+@et8Ma#7XblcZoqP~Kb`qClXQfqfoFQcFj0v^RL$cT8ja;&V)UV-bXEbU1%uMk|>?k`0uAZcJ}%Z&}Vsn"
    "*<@0;eav4YrbiwsV(Wmc}yXiTl36=VCTz$zVkHK3TF?+c#g0Qe2xfaC`U4#eg)Z@-F{E9FczFbyu>@kOp`tbN2Z+Tm`|<1u59NkdW5?V^Yn^I{ciN4"
    "M~Gw`Q0);Bn^vyPbTA8Gp~r}rq1RM0+5E>d;TJc@JAZ*!JF%u$XmGj3Gc8!>+IW<`HhhVV(D3#h+Th39$)?x*obiO+wNE8Aq{X(gEwioDCK+Q?Xy3S"
    "hSBCr!8`jQY4`w`A9)Vk;X@koK@%C$Ku|AN$f-XfkE?r;j1Nvf_OjTGIozbd^jEN_!9yA(<5v{XjCs-3U&IANbHV8CVCB>5ltmwtiL9KN7roj}lLiA"
    "k-`Njo&^|&+BK(mC?Z-ZC7p;28yX|?GekqPXqydozL>iEgkdTm&kdTm&kdTm&7DO6~Y@X>!o~YR7^h{6k-H7ncAFlNtdcSdWjeCTWro`t_%a;32Px6"
    "?Tc7r$E8{8)yFn652eZi4;n`<%GO&aLwNuLL4@SdJzn*S(2=0WD#0Ol93F4P=$94rRY6#6`B^R3`0j55zyC69T{Aox<)0d4U`LI<V-?HH*H(DsrR;L"
    "+f}?JP%GeqBgzK~|k=>wP?dXy|ZM0%mnOw}oceGAe?##d%Jz=}DE{)x%MpyQK<N!Lls+J@l^WNyXasu<B7&E><+`XoLk}&yMJL%v@i)9y3*!jbO&wv"
    "N7u0R~VuE-rvHLVCu{=lxpf(ni5S*($tImXz`jmA`^oO+MBin=N9JFund*@CTK3D%vE&c4W}nDk@s!S^0~OF#@ZX!c~G9sMBc&`7orj|Yh%e$+*0Rg"
    "_ZN9bcJG!e!W={DY#8>dHr^%RQU9H7D6D*`I)!Czaghe4n>6^}(@@l%UlO%wk4zR^uq?v_3+gR*6Fio#%+MX2UzpcOEl}GArYCV@Ns^reNkedTUy2U"
    "5_G-$Zxv1|TA;T;U)$8!WK3xG;yu?QD=7{@*CJiNi&4Vh(Dmy|e2h=%O!B7F+c5&~mJUP|z;$hrSZt2DiRgMAbSBH=-`#Tvyw;i`v+q!WrRn5NdF9J"
    "@?wujhBfHbV4Ua7GSw6ik{Oiz;i&fRvw*xgbAW1e;Tbs-0{Hk1s9_Z*UCGHsWvzk`#A8*A*nEJFa&5Z$v!E{Uw!EmNi*eqIoncKlU$7T&tYMH;fe;G"
    "gV^KXRqc{DCu45g3w`4oO4G&aVg~Ig0>k7{3do&Qt2-?!S^rc;@uW^HOKa-+f3!^pYdskcflwxU4(g7qK%=zcG(A!0Aa|q+!k1yu<#C({GD7blyIE$"
    "vg7So_^ueB5&TnX{i|QX($7aO5Xc*QKW}7NESpIh=Eg7OByE=Qrq9B%+vOLO&A#kNki|Xi!|hduX!dz8ip>&M4X06d0gFZ$hhFNsTbW8pl8}e8q6R1"
    ">}iNuey8`IhSCS$b&&=>TzS*9I;9hAsK}gro_<se*Fzfgq|eHu`zJx$56I*4zX;B0@JAYa0gq_y<KBB3a<Ba1b07`lH%J<0X8zMj!^%7F{JcoR#Ep="
    "KY(yH6kdTm&kdTm&kdTm&kp30I^*Nr%TjRRGDgX3=0l9hJg_}q?Jt^Na5y)MjC+_$uz==S(2E0o?*W~l4)tf=utpRuBdl!Q2bzpi@wr4|y=Z<?G4q&"
    "b``!B%l44A0`nCpEWHNJ-W$e8cmJi$ClYYkvdZ!7R)4u&N8FBn{Fo3p^1?s>?+Ii@cRVE*uz7itdoCBQ>A=B)g{G~f`RnxpgSRpnwpm)v8YyzZbGi="
    "Qv8-WH(k#SCef-}caw)})*;ZC!#+u^I%}t8XWSn60C9C|p~s&I~a&rkdz?_JchQSXp;bPh`^;sWR9xl3`YDxPvE<kIoXpV0}ZnBeMAxnUYn0a}Hflj"
    "Grb1n6<57F>Yx#H{yl{Q%5E^nppKyGF%O2Ce?-5TT=3Z^^F<!xUCNngktAcc_Pf(QnV~oU!Ri4GC8x0z@7#|1*az!v|8GuI*v-^!H#7a7U-c|b0@*a"
    "t!<jB$bqXe1*>=>+e*Kxt&j6WxVgdD&N9|&YFN6e+}h+%NP;VW=6$vbnsb^q%HqQ8qj6cvwU@xiqmz6AZfMjsg;$KlB?a5NGi~v%(M<#&D{QlNL^j_"
    "HR_-=ejGrU~tdgN@dt}pQnJU;Znr5J1)e2BBHs+Lv80u5?!TS2lq6F7EqGDKv+WdO9bDbhStYAW&4b2r3m-u|DSB~DWs?`a}tg_);D>RRX(~|<3<2C"
    "E^9h|03awV&HeU^zfUwIm|q}ABOGCT8%ag$Tm0Cp&FsV^g223O81Xw5HV8Jv0LiF=<Rc&h2=qa?Vg!P-Z?(rgFI)R12d0T0}Q0o%^)JuQu8%+)tPLh"
    "x{VyQ!Hoa9SGAv|X|DF}Of&bFi*5yUbtPMPql!cu{r7W0l&w$e8fFJN^_C&g;8dCKh&{kn%ZA7vyo&&q-`p_8squ*su_@>S<YYc=Nfq<euM<$++h9?"
    "_$EEy06G%#S@Rqc;QVKRf(e?keQhF(tDC{Zr@#UF@NBKOu%uTm#ZLY$ewybOh1a~J0lZDHk_5JjNc@sVVS3Y<tp%d&QW&&b9!{sId?&_>3cG6MAJD{"
    "LiN+6nx(yuj17-od{rJJ9DP7WL^NGcC3L(*rr<fVKM_aFG1t9KiX#|v@x+rdUSz{1sml2>naIjM`&&r_ZNB)DObE^Oe+DZ*|7-UhV-L!BjJfIT+wxF"
    "g9xGY-B^fuIGEeFSbE9<U{~Y65dEYteQNY{?*D?L3`%x>u49qV|RXx9>?#Mm=UX07U_p-~}^dTt=Wz1v7ACgBi=H>VOIgv%1uX-GqQ*9q1$#mR!<)f"
    "G|+PvSrax*k%+CFgB)ppCb!O*IipSTJFPuul#+P?N{-fh?4OMR=j+J3)`@74BWZ+%+ZR~|g53z`6zH5V@Ef>s?l;`)>+tUYx~@4s;RG*viyG(f@69c"
    "uzTYR$QGx`o{l&|~4|YtNt8|Le@po%`3B{|nlV{)$CHLPA19LPA19LPA3N_YvmMd!{FOGGucFh`cjBZ?5-5#c%vP5NXf^h@;{A>h%ur=6Z+EqgHJKA"
    "87&2@FfjJEg<sFagStT?znVUpvc=2Ao6yA6QQkj3n2~W0AW8px@jR{zeevOHFFkt)A92GNQ1E?fcYKwEzq3aPyq=Hq&&={b|0jwR#43|`t+)LiMvg3"
    "9|m*B)X4xIrotN{4b@8$(!&hS1dV*n1+G}J<w1gvnVX77!wroI>A{BDbO)H8B!uTQU}cL6dpONor3tKp(M%f*mt|wKJaMq0A+s>DYp+~^mv78>z=CT"
    "1oqPf}HQ4)cW38zT*Vh_4sc$19Qu!k?Jb@++MIC8*!Md8P64mxE@dWanU#2{)ErrWMwUw!cU}J4|89hCT1k;m1<Q>^P>z%hNH$2D_vP=!y26pcWnVN"
    "~bWt;Bjg7o|vq=DVKS(X^)7>Un?VZU_z6d_{iYIW`56{B$}!PfRnJ53t?0`@cnBn^eV*#+#DEwY5*g0XZLV_A8MCt?}u@@hg1b?L@nZDm%48ct6lNs"
    "gQ*4IMWt)S-nd6Z2@&u>LBakDD58{h`&X64O}4OY$7?u5%g)A~0#FUZE@DblfUeu}aqG+Ud4~JtnxRo?5x7PE!F6iD*u9aRYWdTsdCcrY~mcYVvCnC"
    "toIbvR#iy%4yP|smLy68L1Zz*@XPhBu5F`9zA$jDrL+Qc0WV#aEsH}7SS^)O<~$D-FR1|;@YHvSTZ9MM%B&6Ds^}LEhaqU<lC-9SlDqwN~g}$_pl^_"
    "Aq}F@2c!ff4P9@MNqFAOTapM!8idOqkr6QRUiw=y9ftkvIjOVx!+E4Z1S9YK2gv_#@5{s6s?PLd?UJ=GmZhtGwJcftZh5zC$8l`qtj^->At4DcAqh!"
    "I$Vx&fZGl2d3d0g8OTrQgQz*@^v`nX^Erl*Xhcbl*N-4Co49v9CnYL%nIagQGjqeS1r@!gU^t^wZN7kov-t&D|<l%W=o$pxWTuws<lUF5g^X1>B>cs"
    "xUogXwS{zRw2bkReU0gL_fo`y?>KlLMqyy`S${{`-f*J;Sza@HopV!vt2L$D;sX;}R$<Qse%mgF3#0Ur{mISs}wr)@?|zW4_qAZok$Y?YjG8VbJ!RG"
    "rPyeDS08Vt>y)?|Q^EIouUp_D%l^T7}8uXPL~aP6NIqg3D>hK8Y@H;BXqwHF$PDU7vaSp5Il=PMikfG!UnOfPjF2fPjF2fPjF2fM8}$1MZ#_V~hPgl"
    "hy7?d6rcCTfQ?5=_22;f(hhYjG()rhgeJP+{f;oRGl$*1G{@tb;ij@_$2Q>9`f?4N-{Hb8u*VD%-U%XWILI<ur>WT_nqb@$F<@l$1`R{jw@b7cVuMB"
    "tfj8|3@XW77)bT90^{2%cWK}n)Sqd%jqlNp@C1gYDxIsi$}Z{}jt)r@<<=qh{zr61^Ol>`UP1dr-!@saC)gv-3`XXm-?!^504RNe;nn4}>g88c4pHy"
    "L71i0j>mI#9oEnOa%SJDA#03M}^CLLWwDw~fkFYS-xlx##S6D90&M&NNM_pB%?*MrKtIp!wP}?A!8=W7x{yBrTdDlsmPtduvf2%a!AL<w9Mq(q??n!"
    "R?$Mx&)tp9Pn@7UiPw8%?XEMInmEn1Vjn=U<}_6gf3ipzz?vFtdP<gHq9%;u2wY^$7UaP2u|(2FwjGRx(|Tit<KISuL+S5tOz@5QYJ`X~Q;Pw91{%-"
    "qBRNwORs5~l~Fqb-#@8vWR5kc?jBONqL-M0zlJ(}g$c?83r$#|F{RwrEK>up!f5bsG2&R0u{d>l~BKzt|NM^lvZFWpCbat=2Bg&(E(AW#=X@fSIS4W"
    "^nf;02H|F<HFMX%mPtnI5iPJ`D>HXy8p38Ke9R2iIW4dd3b-Qdy*2)Xr#+-*zy2ns*y*Jzi3jT6C=yzQ#Vm{WpCbfuhM^hr$M*+CR>ww^fOjx+s&^x"
    "HHMGBVOG*Y{N&9Qry-8-X*l`M6{o?p`9aDcLr%kT<TOOC{a%w&z4Bf=WxDur%0N2}?}4x|`sr7j&UG3}Y{^@<_BK21G$c*|v!d<xx2HJ`X{^xKoQB;"
    "$sCOD-w|!u4q$TfdET<t+)7$wZZ{wy@lu>oT=WOnIXsOmuzF5gzUlsdj>NFTP!=>a4?sNxMqZ0~k*S%E9T)+1AiqnAZX{dJ^E_xV~Q?AK3U=hPNy~e"
    "lzYwls3hJQn68cx)lhR5u6PDB66_dH@XZF8Kq!Lr}&3S9UH&?>|nRi}X_&jD8E`t`TjX{RCmMbNB>+|21T)R(<^_cQgGr|yH%|FYAt<4<!Mb`YoGe="
    "j+48VCpo2nYxW2nYxW2nhbFA<S1L?_9Pr2nzUW;#l>p0u!ioPs%VIfvN#vGS3~rvb7+CME69AwbbEjnR^D}nfgFO_XJ!elBixYU7hjd(|jBq+<}J9@"
    "rvk9i~Y5wF5i#Del#PNWG$8HLSlb>dgk|@=E)r2WWg0cCW8p)mSE@c)o<~T=lXfb&wOo`<aEVT#p#*f^#HOUI+@#_Yqc6#kKCn9b<ygK6DN5%^4&aT"
    "A6S9hj78jKmzAfyVR?3`JMP+jzs~5~{ea#mEH29|Xv{2fwnz)hd}%NGUA+q(Y!D2tD=ktlK7wTR?X7wDzK3-N=cRY(4bt4wKwiD%n9VMldsSPG4s5?"
    "$Zx9tHlk>%e#ce&}?1JcU6x|5z{vA-b#JL5LvaEB3FM{Ugyoa9D>zqfwsxt}OC$mfCxy7D{q`0)D9g*u$_oOCa_sYzuX2oYHO5A&Ch1|XSVS`>=S`q"
    "11ufGrOs=OyszyZgVPv}gd{G!;1I6D#Um1Hgm^@Z@g$j<|%9h0MGPY!v{4p-Rqkq6+6zd2zrh;vIK1B#JdPOrFYZK!}V$HxkUJu9<g>Lpj9%o%d$_7"
    "i%8xV$Y~R4+bE*(JS~wWM*twc{?mUQ$>Z>X79Yd1KPt;$RWmHE=1lS)5xKDJvHpush}b`&_M<+`03lQ7<Y?CPx)x``upg;Kh+VCWnJTE9{x#CKrue*"
    ";Z69IbySm2M>g^bV+vJW6+D*mqp8x!je#4oL?M4nHw}70F+joxwv~pI4{Xhwsr(Q{w;&Xb=@;+Gpto|LYiF|$iNw`JuPU4695&3%dT5{f@-dj`wyNm"
    "XhrSIV}q*ocUaxEvO5obLDMYGO|%V3(__IBSJ|yQe`Hr{7d~g9N?!tYY5FvvWKHW{wCSzuzei~_lP^&=`0s~Zn*0K2mg9iqz;7H%<+2y;uC?!iu(16"
    ">7&WZ?uFYiK`>tKBocy8PdC6}<Tu^ujE@fKxf=%DN?FE}wvlK1`|C_ML(suzXy_9*&4{SQkq8F^T&gX$clDH38=s@$PAHo@kydA(*QV%l$+hJf=sU}"
    "~vJI0;`0a5XBV3QhFecxuZUjCL{qeA3UuY!m$dk>s(4te|gEOOi4_w6dp;#aJ;rLTaHFmsa0ym|9K)yQqq8acK59lN?l-f=&0N-()?@2?yxl)3A|--"
    "C#t{b5)VL~dx_^1TW<EFvY%+|7_%_q=acYZkw3wQYP4L<N}#s^k~_xIzwRI3%gl)y((2Q=j?3qrfks$@l%rj>(;u0uU2)JOcMjlW+Teg}f8>zsl6gz"
    "Ktn+_lt0+iMtpMOMTg`veZLW@`L|TPu~6nOolG|uAkMH9dXFcU-pk&dF6^ZcsP9Z)hp-h-M_!`XKgrm)m1!!qeo%jzyY4XY?eB7?AUC{ae$EjZzCuF"
    "7fV1uKtMo1KtMo1KtS+62ZGKlQkbJG4Y`Q#X^5c4KP(Gk&d+|$EiTgyf;e3O^eg!+G8xhxtfdZp482$VMSM-C?q34Q+oF|Q9O`B~^f-^+p5@WovD%I"
    "8hM77ISY_uF`|r4awoXGbQ@H@+oCN3G|9Kv#A>YG8{@@p8>om|6&rkOaQ0pc^dx^QNxmK&uP0Y>U8TO3Z?&aYqbn%pZ5IGIKi+P-ek<IQ_d49Po>DY"
    "b0#_YJ_QJqPcUzA<iSeSH%r1?dG0@FQ7V-^goYhR>Xe8lP%_g)q*VR6}h$?aORB)=qBQZ2uha*2la$2w@$dDlsuQIuPdyg-~CZyOY6E{M*H0ie^k-U"
    "kXdR-L82t9&s@c0sV@I`sdvCi~GZYt6zUavIX(-h?E-u%**mxg<hu#geyb>bTWar?>Bc+eJo3S-JWa%2SiPZC5;`ZLT;C7jQcbjY|$uep%0UR}72&w"
    "oC8SnZ=m}ZSxfKE^`JX9aEtq?Xmm;=nec%L+{3LNxAs2)hF)V5uyW*?I*NN;@ra4URiFTF9pe4x_q#HMl9W9r=fB3h|MSK`-nS^$?dxy(3?cLg~<uo"
    "*j`VIxc|ZkP41y>4nC)0WJj!1IeCn7iw3T2Yo~3F%kPI}&o7J)OL7yf9WedKU<)jw4w5%Iapt0)<<XKPGZF6fU-uoI-f{FxDjV%Iq(*~9yzwCJw}hH"
    "K(FV_k&sl9Xa_^C+bb3)?acsD8)u*k2y0Y&%rM92nX)s^(9h*+O;5iG`@g%TI<DX;1W$QY|X(%AEzveVhyWh5}vC}a1251%LKL>0w>@-+*zhl#2$$Q"
    "KDASOuPHC^oQ;&U1bXCMcc(@?;YcTMa+0P4m5EK=zIM5n>B<4wCpv-n3=+xT}tP?WfX3Dlg1;(48h_IrUtQqkMrL>|jacISo<KtzzcyW+9bISoZD_E"
    "(*T=F8rO0pv6+e+7hvHL<_uG?b9RQ|C17W;qSL4*{>ZmN_o_)_(_4LGE)EvA@n~D50`*ISuV!M`h=58j9yQ4g3GSo;?2uj1s4TkQ1kYfPjF2fPjF2f"
    "PjF2fM8ZmLvIJuJ*iIYpMvkTC9CauKKx7rpXA-pwYYLsf*?E0TIwjeFd$!=CPz1nY-O%1K1cF?{3$-kyN8E-Xal<UVbv_oG@uKt|4dFp?Na6>>-4~!"
    "FMpkzyrF9$5BbB7&$jFxqsUMgLK&5(oy}<IMctFqy{y239q1@TwR=+CDTq^i9P@Yr^ERT+RjawnF76x)bxM;XflklC$F)YwCAX?w!u-PQq&zz0$xAY"
    "$!R`RksVM+dF2URlolDfqKW=r1`**e$E5`~>=?s$8Xs9e7-(!mi2X-aPIMBTDdW}nzy&$<joSxq{EY6Ha=NC{*7Z(6>FYPpB=Lb6^>Cu+nz;(~*wU*"
    "tdR4!rrvfMIRe6F`3$xVcMaQ7q|BzGXmdrZ6TgthKWgYT-Z=ygcho~u}P1JzoSyqhn*L+ut77RN`$*@?D(&NB@wK1Mm^y*piPSnPN0d01}{r^nmoD@"
    "JxWeRWR5??2ROP%pn0mZWc23w^A>yZ5wCFG-KJ4$2b4ew<(*7W;8KB5{6U+kkBBGFME}yCYD*<mSzv(b`4X1+Z50cLmd;^5$rXIZ&a4<WsqEE^^`cu"
    "2jE#e3v64EMK1N#{tXcPigGpEG)JpJre2@XT~B!Dbzj54#_?AnTFzcTN&;zJP^D4Eu)g!|CrJ($}dVyNE5@sPWX{<e;WWs6`Y}TVy8jB`4rVuBaeLQ"
    "yGE5Lzc4nUn7YYYS9a^pdsH6UX~>MVa5@c5o4#$+>lQp~q0;xFRzY_Ii-L9<);?cx8sK-+B2S<`J9J>@n>LMd*$WQW)a#&Cn7Rc<4J)6wnJkyT%{UF"
    "e0Z~Ef&JT4Onl^vGB6(*Y2Uc0)<aDPYe_p2{b3a^)%W25m`{7Q*_BW8&|6{8SE)^8TZ)G^ln_q>ysyPj(Kh$ZkT=qK3{3W|<!}}m2NZ(!|H<&MazCx"
    "bIVt>tP*#2`w{)*MM>gVWAi#x027rkcFskxj6_L+vh(-o(|WZC(%O4+vobUfk&Ltb+l+Rt$swlZZe`~xcc-5>5W9Aq6O$$y?W4gW>*slQrs;xrHt5D"
    "*X$5D*X$5D*aj^+H(4R-J}?We^mH;d@~ugD11~0orNE=b5%Z)d1b7ha(`!myz0ytbk-EYpLURp<mq>m}dUf0RAz&s4Z2sIjS?h^#TtEzW$ga(9pe*x"
    "e*%Q1yNh-AZp!IL^EP()>24n7ezQSf9Q!>W=>zljB{frIOiYV;33Zs@Q{D)x!IN-R~(-rNw%|=`tmc#f<Vy(t0eeLgD{2{WzYEh8NNr`%TxBDHOSyu"
    "#$9&Bz*d*9v9QSz@?80ZUhm%bq(Lt(YzTF!^BZh#dHZHp*pE8+pj!j<!of>3gWAdKtX4^Re=y}e{FGkj+4ZnNCof#+j%k<OKv~7}J|0Taf!&W9bdvn"
    "~V7n~0#uJxjSNjVI)c)Ux+W1IwYXbSkuFX!Lys*jL=D+$GgVz1gZ|e<^JW^H_HrTzg;)R}gpwjq9YZUcd6zkEgzJqF(l=lVGn8Um8j6o}H-|SCo*53"
    "!o2M>qnfa}21dV?glHrOFcuk@y6*;U?57%ruDzXDViOs-k_af(v(A9e)22hPCEFMq_Sljhg^^UCof4yUy1Vt*3b9JqmzsAo&87ba+>YUG~FKd;wI%D"
    "V$;?c^sZtF(N;AE$S<2WF0TpHvpsI|A~;26qhI)1dL9gAJ1W+CV|G^b<BpG4KgT0F!&Jc*3YfwJIqWUgva520s!^U~*V{qlTAUJbrCUO1tbj$|{+AO"
    "-lj?d{_J(EJ^V~e^yag?+Q!v>wK9AYFY)$u5Oa%Vdk=~P2PyCu+f_ced=YS+H?I2TBA6(rnRRryT%!k7S{XHt&mskLCu~--LUM24X3E48hP;OGe)(f"
    "cwr!~UU$N3ua(_>_-U<4nuAYTo?h;Xah2VFC-BIc_5n&i{5ud3b^RQ8#NLkqm)w6NaLY}HflWUb0Kcg8&%h<YftJUBPii;<?1l>gNC}4ChSOZffV0v"
    "6AY2Lub^wrTD8E@*O5y!mwA3NE)I0#(;+~%{9Ny2Oz<wBj|D*;)oo~V@4)|_nW()%06?eV^+%$RMQQ(ys4?~V60JI4P-T^+5`)c4+_)kJ|BO>33cGd"
    "UO>EwfK^1yv?DMW5q4M1Gb^HWGf@9KCxxv29O%&r0tu*iqrfP2Q|!H0ksm&AAp0BOP8U&4ZUuR-LuFiXuvOZA*(mh#`jkY9po)$?YxB*&Su523Qxkw"
    "3^HAAJXeg_t}5$?3B11R&c0$$cU^^IPl4J$0FTZehv}pNCJ>@e|Ind+N*n2#b91SFl!?+;>jdfAXPaFGC2)K!*RWf&5=A0RaI40RaI40RaI4!T%tqp"
    "*>ygo>bG2y8)1dT9JkvXGz8X@<(oQnQjoorG?YK?9Wwy-(FqnrrS}|rFf;oP@PWQzp&D}iM|)PHsj3K`853;kL2BpoQBTPnL7=_WR6GdzxR<@iv75u"
    "6z&2giYKP$!9|W*9&wWY-BYu+Ir2>Xk{PyR@<lWwS8aGz4WJvLMbS7@&RXEX$9Xt%?L1{4MovSS&uJL_h&`w%ZnZ^SSAI#;<k<IR)c9vjxL?)2nexj"
    "D>)i<t02-4Mbx#rwT$&kFPu|e%5tk1H^H^MV?mVqA%L*IaY1N8PTioKg$HH{LwfhTNlO(&UrAwAx?#)WGQ-O9^el3#j8*Ny1R`hLiw#ssAJxR~eZ$O"
    "S~zN0l`r=c-B<p{|N>%2)HoMAxsG?=l|pk8%Hv$H07yY`*YG)W8V{CU;t+bCyE@^)PLC9V1VPJ?RllNPVM?|>tM#eVzFN8pU?>OiS+^q}1<?cCy{od"
    "(>%2$6F;4ZYg~8P(+V7O$jyFi_dm?nmLS@@u_WMSiU#EX%F-r2NQaK=(8>W2Zs6?0TzLUcS0Q?%4B$wh5Alx)l@GIQ)|S%Yvz@&7tFW8b%I=va01bT"
    "0G*RW1$=^_FwUY#w39W7Uj8B?zl9&%9n3}<mh;W(u$o1Y1c+yLYiIe%lL2jp~m3)*tgZq*lAFtmOG<x<Gu_&f&t5}vS6n{yWy0@RwMTveMW1P<ktm@"
    "s#UjG-F0Q(_eHhk{7!@CIB+Rwr{OmsAS#_@#O0dPP)4eA={?42z<N7Yw$}rY6qL^bAMG^wP63Y`2mS_tjG*V$ihy0GIuG+X4FkVHh60DvFfdK>_S8w"
    "<eQ&@hr_=Dphf3bQyWk8g_D`a-09`+>?&{{5ISqqnfxlvN++XonjN6dY(EmCzE!a*2mhNj#gZBii6(-++W^}$*4b(dgK7OZR<Sh^qR>gk0?AuY<Avu"
    "%ztvs36oQA<az@5&-X*kUyFTc%{oj46-AWj1T0RaI40RaI40RaI4!3-hjM)Gzv$&!i()-abc&-6?~l27dKnM7@Y(9O)bVb)TAi`)NCKhrR0^ioEHPv"
    "=>IZ~lPq$Mv0jlJ}-cGBb7>(xpF_(@;6Dk*VH@P&?D`IyZSk&te|($Df`hIbHD%+&!tEwbVa6j~o~jNO!XW3wKv8k{0CHfya1k4nb*<hkX84bg*GPc"
    "iE*KE4)d0dWAdXJNgZ+(YEuHh7#vihs(<N5_?3JUFl5+0nqB{s}kmJ&kbv)ZfSOi2Mz_Z^bh#=p3xem>6N~G<HRA#FB;e%E#UyQ^-c{X$xO9$%aTjI"
    "c}Zqvpah?RN#OyY(T-JTd3KpQF3YU+W&+p$P^YtB`9(D)Dr{^UY)mY5w8`>oFu6{L$!W2F{r#3Yz1@HGn>xKDw>nT%F1wNP)g*6f$AfB{B)_huQ<k3"
    "cWw|78^~#$qPIRWBl|Iw3_l(X6w;SwGjvcbQ*-it$*pHnC&C27=4#~h_KYg0Rci<_lL7G|VD=3mnojAd42o_O??`e?a*9HrU3l7*@WPOL+F-&f~<Q}"
    "b6l3f+*k&Pd5hb85mE$KR&qjyW3lUy`*BwTEqIA9Bi1`b4uIAFW<ZVg-t7F(WL>Q2LL;G-l4l?wo+jdmLH%l%ojzkKw>FAQqOk*}$2;@sNS9z|k_D-"
    "Mg}%b`;cYP?<SH0U>-wwP<=;p<;Es3o~I!IE<2acf=K?Ry?m*`)A!6wp^H&Q*5z&B$rk3n+chTgXs&t?D$~00%62_aUjc{R75nsLAT<kkiopGMwf*i"
    "kya%z+ESKcmETo)8ML?ypJOeBzgC}58vx}iy`-YhM7@jOWuCA)6jdi>NK2UN#4D0PA5OtX+UDX5sCdvk<-xeBevN8;ZDOq)oJkETM_$dr=j=9aE1pv"
    "4WF&c!(Hz*+*uL(4Huyq9k22^4Zq}Z8s`5Tv<h9A{C<Y~GF0~7*Q%NGIt^8Wr~G?V_F124=;w7B&Jw4A48&<5ARr(hARr(hARr(hAmDKtibxEO;R}h"
    "|D?>wR3`yRZ%0Yx$06PtWJem>D)dz&B4(@=UfUX3{p}PW-J*=f3`%1OLP?1I6zZ`W>%2jmqx*4y&!^43t7T^jr^e#nb8Wte(5^JeXd=~YHDk8C;mAN"
    "3>hcZuBE?20V@rA$V%e=(1t2FBAlxUxp;G7Qt4|!pjhy3|hW=oDLj$1(qlU>t`SVGSu(ZLFg;p;KbqUlan;2S^Sd$a>QWglLT&NQs#F1uzvuu<x6Ks"
    "f^+1qKZqOlo-taD|QCz|ySh1vWSCq!UDKe8fW_oHncm)+Xr)@J3ob3G~{)K^RbW0lUYr22dvHIPkaPK=3eJO3?wFEt(RbT#6EWl|dH<gdnQ{{^@Gb4"
    "gkuk>V_Pl8-Y<3fP+R_0^Wqa8(1yMZs71Da#awuP?Ge4V9dA?SWVJ-z|)2~T8_c3HFg7Mz_1C}Ow#$l7sdhqN8wWPc9@4M4{W~15^w}!NN*4P0%&P+"
    "!xXTZmBYa130{k49AdVsT>@-YML%!_TT#m+l(|~c56KN{fyG=S4;+SrYzVkpaY<w&z#XD9zY5NPySMvvFb@hBCxY@oEtIs7!xhp`0jfzg0&Gr99ykV"
    "?RC2hhR_!uix5$Qprv;P4S~aN<d7O(}Isv?`xa_hq;0@K4qzmS&?E;j&u@gA_aaeXGI;Nn-nXCGN-GO%HZMz)?f}e#%vJzZb*8!|HJR^!`V3!A$JrH"
    "Z!0w_a`JaRpZDmsBPsNV?lsFgi{lEF_}T?CYytL*6CtT|*L!++O6{-=U~fPjF2fPjF2fPjF2fZ(qb!h9S6aWujbu(JgKBrQSoYxU@ioCZ-W#;1j6Dm"
    "|ERx1PGC9()q=#=>ZB8%w9|8-?VpEijNwux32_G7ot&$>%hno2WYmXYMrME>N6e|LHTc6#GSSSQ1GXwV;Zzi}?Llxygm8ED!lto}Dc@Dv3DSR;hixZ"
    "-6elNGGa~tQwfO1U0P+SFWS33q1909`baCr|cuhX&9K~F1vaOF#FU!psCe=El@SNuLf$ftR1*x`hH+?D!YKq55IUSGj5@Tod(@HV020615Xl*%f7=f"
    "+Sm!Gkaj&Vxg=x2AEg6F;8OA;E%sAhMLTeYV4`Y0{4S}DSantpgJ!R?19Ajzgyf!2Lk{dT=t{uiK$5o)HU2U9(IpYsY0zx~CPz*3_Fn_1VS7Ng0az_"
    "H$=mx;pf#S~Y0$0(CU@g7u(n{a-*X6V7j3dtvj|unieBIhV6h+H6v68>$jitcSO=FvP6M5}|0pU+2e7wjx<IoVCTRDEU=dAz)Cvka4T#*MoCmByn*1"
    "oL72Iw_JqfH%`4HnY1Q~K}r(qO$BdF|d^r}LBH6(`#Izs9auzFDDLHIRN83R>=N7)A`x+J07;jVl)!(CygL0f?2aO2KE81-8UpzUI(!LSuHQFR8-4R"
    "9J-Dx_P>D!cC(U0vcdkbyW21Ox;G1Ox;G1Ox;G1Ox;Ge^CfJ3zh!-=lm#L9B!L#5AZq-i8PPuj7}&tbk9e}1%_Blo%trZ#Q|Ls5odE;umhcGh*gyLy"
    "1-9<$s>7Z3w)CIW+Zv9n7PwXxu@aJ;WXe267U@q=O*}Do-+*%eM@-AzxLf(k~j2RfIJrFU_;$fKmS)0?XO(?To+if519w(^hK6^*x@@o29KcF%^jFC"
    "b}{6byNbK)${yhGD2u@E3*89RM)yIWGsud-6W8T{)q$j9e=BkZyhwEx4TH9feiJa-k<$>TRp)D9w6O>rLCsP?QIZkRLQCGR-9TqVPD4bM1C$?&_>k4"
    "u*a9j#b&I+k*xYEYzx6htHh8W9S|f5AQrbK%d1G>o4qw(li~U=HsZR0^-9Vcb&KAuSB(F){?kf>FlJ1pxVDocH-ujKe<UnG7fIidkQJ^*{;C5Rzi-F"
    "a~;WWf~od*4dz+{)r2kwdx|8cq`&Y%Y7;c9G$<Plgz1HP;QofrwJ7ozh91HkFU<jyOA9@Wa-rd$9VF4<h*4b6aDG7kJv%@RP_U?4!BG4bq$MTB`cL+"
    "U)BJgDqJ_=VT01K8l{Ku$vmK5qQT5)S~a)^{D;6>=J)8u-kSJ>U$&TIn=+yVz+kUILox$lGoOTAczP!B`Efb!GP)Lgd70AOmq42nYxW2nYxW2nYxW2"
    "nYxW{=yKnqb5Ibq%arSD?>xaLL_+?n660G0PQpsij~V1Y5_s2hbK@(#|rYp=pzHHrCvOXL~YdHC(+3w$M-5kt8IL0Gk(iQo*&>2H1w@RHpk-WdE9y*"
    "eASLc@+@nq>>#o^kl3Hfvu1qtS#Aztx}9fNnZ8QzqH_|Yi^xS@9OWVZ@!PW{#}&_^x}^H1kvDXrD>IV4tibpsXqE2D#_IyF|B8nLHGASL`@9XzjnEu"
    "rrvR{OtpJ$yaR7`;I9L=GIOsfZP{CKt`V?w;lz@NAn*gxs;EZOi5>E3Z0nlpjv}W`<J6uhz0>Ey=0XQ_%OS#}HwG|P;%A4gG_@^BI31?VPpjihwnrI"
    "F<gVMSYISg2|m>e!;m75W{4Zf#=99B2OVQOqf9B?VSN)10k;Q(IBik5Q1535j?8u%ZOUX?;iVRD>@9`ai8j2PMh-Y!lCrfM~$kwTw90dpmDlc7eQK!"
    "XAP*@Txu0atZbbV*#*1T&R9EHt?dZO90#(Zno;Yh~4;0qu%1Ve%B3!Aq`%pR?elQ08>m;S93^KR0KE+@dR>_fqxb77gAN{Gv1|rkCBS%~fVp$_}e*R"
    "oBQfXd2!w3^+K-Zq>N>%1-``Cm<joARr(hARr(hARr(hARzev4{<ICfFvHMSA<2`2mrEHCjjC^a7IppI1%6pq(gA|m>0fEwX&A_)=MbhfdMwTpuY=}"
    "hh1<RsW5BC*>`z3QXw8KychW&rTomD263{5N9=#{>$4R5aY>{R_w*wE;y2vnqI4?{`ExJNmOKS1rBP2Mqq?Pj`fC*RS07o`9$2uVvRzTCjWy$?*SR@"
    "F=`fGeFdtoyQJ%|Pb~6Afp9ui1I|ZM!4Smz>Sar4ops`}b8dgB+zzuk?(_jTa>1_nS(!$8<GCN$QsR@2q<*7LhaTH)wXIjA4lmL)7XR4AnoT0U1$s2"
    "LlBZvc&!x?7Un}EAgG-Dy2(c9IIn&gf5Y^nMNHOV^)2V|g7{F1i?<)H(>=wh6P%66OKdrin`&||S5TPeI^zY+dv!X;6{w7kr&q;^Zi|1cV`nUh63ji"
    "IG#<OaAN#UiI@au}eDm>ioHyyS5AR5M-*1}J-t9CN^bFw7d9IsE!c(L*sStQBL)WW<3i`fwCoA;ESUP(abdGI-P!%W05Nc!rH_@WhcTL!1Tz0s;a80"
    "s;a80s;a80s;a8g1<C`9SJ1%hgeea*lGYIZT{(EKcCYeO7f}BLyO?69(-kU4_oqnuOe29lWdM9mq7Ap07c`hz#sX@voRj>u~l#w9GSV(fK~QCkJErl"
    "CyoWH#re=P4GlvRJmmQN$85-P(t<8@-*&DroxBGfS4k&XffbimDk;peb~WeSf8!x9X1D`$Cf1?uNu#`H8f<EO8Uap{Ss@{X&jM(?aA>qK0SbOCZ88%"
    "8c0GJg=|oOL0E^2=Lbu}2QRw&W8UUQljCyWSP-rPP9F+J~82~k!QE?iaa8YHI!wSD&lne{lm>kc*l6L|HxFl~Fm0R(4;fI}dl6N(a^PXu?IduS-9E@"
    "Wkw^9|c-()gZorc7D#eVEGP^cs@VDVH-LZPM9ICGpJB$ru|C=a|VTz0r9rNcAYkd=b-fa%+`1~`})^7EW&fV;Pu@lsk?dov^Un;Y3>S9bx>XhfOIaO"
    "Mv9o(k`(6DEzOQS_MxPxV2;?JCh>mP*;-7es5Wk;ACMTrInjb*8~e&NL7Z5D*X$5D*X$5D*X$5D*X${KX+i0|11rXb3VxLxFiEXk!JiPAv?;LF{A&="
    "+AKk8nP&wLPMOr)LYDZf(Uy?4|)|sff#$nANk0WeB_;I$iYG6V=r|p^GfVsFBNCr6S>(lzR1HtugtZp7?ayM3DQO6AaBU<k-su)@-$PIbBhR=k_e(~"
    "@*(Ci3KHxY@A6eQ!x!jg9z0jsNhfzQkhb{*1Ox;G1Ox;G1Ox;G1Ox;G1pmi?de8%-oTUis8sT7;!NH)InbSajjw7H)OPSE}n5b^4ml@u3$g$LJLgeV"
    "@>gReBTpSuDPeAN~gVa0=rvY6Dz%BMaHe0bDm!wI?)Szyu4`xmN?4Lw#;v#<!y@#R(`E+jr&roXFGhX8>yXt(l6RtgR8puGL1_A;C0s;a80s;a80s;"
    "a80s?}+0?3*ejl1qg={e>-wR&bw1N}KJ)fxSsUqYe5Hhn3j4$W0fKhuEUQ|M<#-l*dvk23Gg)M>yf`=7^Yz$L+XsMIq%(?BcqT;xBREx9m^JQgb)P&"
    "1ly$)(NJs@2L~hJ)P5GlPo*e{(p?o;Y9GiTF(h;xrHt5D*X$5D*X$5D*X$5D*X${2#-A0%*!BZ~"
)
RATE = Fraction("2.995")
CUTOFF = 450
W = 18
CHUNK = 131072
start = time.monotonic()


def tick(*args):
    print(*args, round(time.monotonic() - start, 2), file=sys.stderr, flush=True)


def check(ok, msg):
    if not ok:
        raise ArithmeticError(msg)


def parts(n, size=CHUNK, first=0):
    for i in range(first, n, size):
        yield slice(i, min(n, i + size))


def cost_table():
    raw = zlib.decompress(base64.b85decode(SCORES))
    return np.frombuffer(raw, np.uint8).reshape(W, 3750, 5).astype(np.int16)


def machinery():
    # Prefix context, previous height and a suffix feasibility test.
    tab = cost_table()
    c = np.arange(3750, dtype=np.int16)
    h = (c // 125) % 10
    history = c % 125
    root = c // 1250
    successor = np.zeros_like(tab)
    best = np.full((W + 1, len(c)), 16000, np.int16)
    best[W, h == 0] = 0
    for j in reversed(range(W)):
        for d, dh in enumerate((0, 0, 1, 0, -1)):
            valid = ((h > 0) | (d < 3)) & (h + dh <= 9)
            first = root if j else min(d, 2)
            nxt = first * 1250 + 125 * np.clip(h + dh, 0, 9) + (5 * history + d) % 125
            successor[j, :, d] = nxt
            cost = tab[j, :, d] + best[j + 1, nxt]
            best[j] = np.minimum(best[j], np.where(valid, cost, 16000))
            tab[j, ~valid, d] = 16000
    return tab, successor, best


def initial(limit):
    table, successor, best = machinery()
    keys = np.zeros(1, np.uint64)
    state = np.zeros(1, np.int16)
    budget = np.array([limit], np.int16)
    total = 1
    capacity = 50000000
    for j in range(W):
        size = min(capacity, 5 * total)
        out = np.empty(size, np.uint64)
        if j < W - 1:
            counts = np.empty(size, np.int16)
            left = np.empty(size, np.int16)
        stop = 0
        for sl in parts(total):
            z = state[sl]
            for d in range(5):
                v = successor[j, z, d]
                b = budget[sl] - table[j, z, d]
                good = b >= best[j + 1, v]
                start = stop
                stop += int(good.sum())
                check(stop <= size, "initial capacity")
                out[start:stop] = keys[sl][good] + (d << (3 * j))
                if j < W - 1:
                    counts[start:stop] = v[good]
                    left[start:stop] = b[good]
        del z
        keys = out
        if j < W - 1:
            state = counts
            budget = left
        total = stop
    del state, budget, counts, left
    code = np.arange(1 << W, dtype=np.uint64)
    singles = np.zeros_like(code)
    for j in range(W):
        singles |= ((code >> j) & 1) << (3 * j)
    check(total + len(code) <= capacity, "singleton capacity")
    keys[total : total + len(code)] = singles
    keys.resize(total + len(code), refcheck=False)
    keys.sort()
    return compact_union(keys)


def symbol(x, j):
    return (x >> (3 * j)) & 7


def edit(x, j, v):
    return x ^ ((symbol(x, j) ^ v) << (3 * j))


def extend(keys):
    # Positions refer to the unshifted word until the final shift.
    first = keys & 7
    last = keys >> (3 * (W - 1))
    plain = keys.copy()
    joint = keys.copy()
    ends = np.full(len(keys), W - 1, np.uint64)
    active = np.flatnonzero(first == 2)
    if len(active):
        orig = keys[active]
        depth = np.ones(len(orig), np.int8)
        op = np.zeros(len(orig), np.uint8)
        other = op.copy()
        end = op.copy()
        for j in range(1, W):
            d = symbol(orig, j).astype(np.uint8)
            eligible = (depth == 1) & (d >= 3) & (end == 0)
            other[eligible & (other == 0)] = j
            end[eligible & (d == 4)] = j
            op[(depth == 0) & (d == 2)] = j
            depth += d == 2
            depth -= d == 4
        check((end > 0).all() and (other > 0).all(), "no matching endpoint")
        end = end.astype(np.uint64)
        x = edit(
            orig,
            other.astype(np.uint64),
            np.where(end == other, 1, 2).astype(np.uint64),
        )
        plain[active] = x
        l = last[active]
        merge = np.flatnonzero((l != 0) & (end != W - 1))
        e = end[merge]
        h = np.where(l[merge] == 1, W - 1, op[merge]).astype(np.uint64)
        check(np.all(e < h), "crossing blocks")
        z = x[merge]
        z = edit(z, e, np.where(symbol(z, e) == 1, 2, 3).astype(np.uint64))
        z = edit(z, h, np.where(symbol(z, h) == 1, 4, 3).astype(np.uint64))
        x[merge] = z
        joint[active] = x
        ends[active] = np.where(l == 0, end, W - 1)
    live = (first == 2) | (last > 0)
    append = 1 << (3 * (W - 1))
    joined = edit(joint, ends, np.where(symbol(joint, ends) == 1, 2, 3).astype(np.uint64))
    return (
        np.where(first == 1, 0, plain >> 3),
        np.where(first == 1, 0, (plain >> 3) + append),
        np.where(live, joint >> 3, 0),
        np.where(live, (joined >> 3) + 4 * append, (joint >> 3) + append),
    )


def state_space(limit):
    """Include every one-step output. Compact the sorted union in place."""
    init = initial(limit)
    n = len(init)
    tick("catalogue", n)
    buf = init
    buf.resize(4 * n, refcheck=False)
    head = n
    for sl in parts(n, first=1):
        out = extend(buf[:n][sl])
        for j, x in enumerate(out):
            take = x != 0
            if j >= 2:
                take &= x != out[j - 2]
            insert = x[take]
            check(head + len(insert) <= len(buf), "catalogue workspace")
            buf[head : head + len(insert)] = insert
            head += len(insert)
    del out, x, take, insert
    tick("union before sorting", head, head / n)
    buf.resize(head, refcheck=False)
    buf.sort()
    return compact_union(buf)


def compact_union(buf):
    head = 1
    for sl in parts(len(buf), 524288, first=1):
        new = buf[sl][buf[sl] != buf[sl.start - 1 : sl.stop - 1]]
        buf[head : head + len(new)] = new
        head += len(new)
    buf.resize(head, refcheck=False)
    tick("space", head)
    return buf


def find(keys, trial):
    idx = np.searchsorted(keys, trial)
    np.minimum(idx, len(keys) - 1, out=idx)
    return np.where(keys[idx] == trial, idx, 0).astype(np.int32)


def power(g, seed, cuts, v, z, steps, separate=False):
    """Sweep by newest-contact band. Only separate=True uses a
    fixed occupied-B input throughout the entire sweep.
    """
    spans = [
        slice(i, min(i + CHUNK, hi)) for lo, hi in pairwise(cuts) for i in range(lo, hi, CHUNK)
    ]
    # All sweeps only propose values for the independent integer check.
    y = v.copy() if separate else v
    b_only = np.empty(CHUNK, np.float32)
    scratch = np.empty(CHUNK, np.float32)
    for i in range(steps):
        old = float(v[seed])
        for sl in spans:
            a = y[sl]
            tmp = scratch[:len(a)]
            one = b_only[:len(a)]
            v.take(g[1, sl], out=one, mode="clip")
            v.take(g[3, sl], out=tmp, mode="clip")
            a[:] = tmp
            a *= z
            y.take(g[2, sl], out=tmp, mode="clip")
            a += tmp
            a += one
            a *= z
            y.take(g[0, sl], out=tmp, mode="clip")
            a += tmp
        if (i+1)%10 == 0 or i+1==steps:
            tick("step",i+1,"factor",float(y[seed])/old)
        if (i + 1) % 12 == 0 or i + 1 == steps:
            scale = float(y[seed])
            check(0 < scale < 1e30, "trial weights")
            y /= scale

        if separate:
            v, y = y, v
    tick("sweeps", steps)
    return v


def graph0(keys):
    check(keys[0] == 0 and len(keys) < 2**31, "range")
    seed = int(find(keys, np.array([1 << (3 * (W - 1))], np.uint64))[0])
    check(seed > 0, "seed")
    tick("seed", seed)
    n = len(keys)
    g = np.zeros((4, n), np.int32)
    missing = 0
    for sl in parts(n, 65536, first=1):
        for j, k in enumerate(extend(keys[sl])):
            out = find(keys, k)
            missing += np.count_nonzero((k != 0) & (out == 0))
            g[j, sl] = out
    tick("exact", missing)
    return g, seed


def project(query, keys, value):
    # Remove a single contact from a multiply represented block,
    # optionally retaining that contact as a singleton. Also allow
    # forgetting every link, leaving the entire occupancy mask.
    n = len(query)
    chosen = np.zeros(n, np.int32)
    unit = ((1 << (3 * W)) - 1) // 7
    single = (query | (query >> 1) | (query >> 2)) & unit
    chosen[:] = find(keys, single)
    quality = value[chosen]

    def offer(ix, k, j):
        for cand in (k, k | (1 << (3 * j))):
            candidate = find(keys, cand)
            better = value[candidate] > quality[ix]
            selected = ix[better]
            chosen[selected] = candidate[better]
            quality[selected] = value[candidate[better]]

    # Collect the last contact at every depth. When a link closes,
    # either endpoint may be an end of the entire component.
    stack = np.zeros(n, np.uint64)
    for j in range(W):
        d = symbol(query, j).astype(np.uint8)
        ix = np.flatnonzero(d >= 3)
        if len(ix):
            w = query[ix]
            last = stack[ix] & 31
            a = symbol(w, last)
            b = d[ix]
            check(((a == 2) | (a == 3)).all(), "link")
            prev = np.flatnonzero(a == 2)
            if len(prev):
                block = edit(w[prev], last[prev], np.uint64(0))
                block = edit(block, j, np.where(b[prev] == 3, np.uint64(2), np.uint64(1)))
                # The first endpoint can be in a different position in each row.
                offer(ix[prev], block, last[prev])
            middle = np.flatnonzero(b == 3)
            if len(middle):
                offer(ix[middle], edit(w[middle], j, np.uint64(0)), j)
            # Split the block into two multi-contact pieces at this link.
            for_split = np.flatnonzero((a == 3) & (b == 3))
            if len(for_split):
                two = edit(w[for_split], last[for_split], np.uint64(4))
                two = edit(two, j, np.uint64(2))
                ix2 = ix[for_split]
                cand = find(keys, two)
                better = value[cand] > quality[ix2]
                selected = ix2[better]
                chosen[selected] = cand[better]
                quality[selected] = value[cand[better]]
            end = np.flatnonzero(b == 4)
            if len(end):
                block = edit(w[end], last[end], np.where(a[end] == 2, np.uint64(1), np.uint64(4)))
                offer(ix[end], edit(block, j, np.uint64(0)), j)
        stack = np.where(
            d == 2,
            (stack << 5) | j,
            np.where(
                d == 3,
                (stack & np.uint64(2**64 - 32)) | j,
                np.where(d == 4, stack >> 5, stack),
            ),
        )
    return chosen


def adapt(g, keys, rank):
    """Coalesce missing words across all choices before looking for weakenings."""
    n = len(keys)
    total = unique = 0
    for sl in parts(n, 65536, first=1):
        if sl.start % 6291456 == 1:
            tick("project", sl.start)
        dst = g[:, sl]
        raw = np.array(extend(keys[sl]))
        missing = (keys[dst] != raw) & (raw != 0)
        if not missing.any():
            continue
        words, inv = np.unique(raw[missing], return_inverse=True)
        total += len(inv)
        unique += len(words)
        sol = np.empty(len(words), np.int32)
        for block in parts(len(words)):
            sol[block] = project(words[block], keys, rank)
        proposed = sol[inv]
        dst[missing] = proposed
    tick("projected", total, "separate searches", unique)


def literal(keys):
    # Reconstruct the blocks from the stack notation. A label is the
    # position of the first member of the block, numbered from one.
    check(np.all(keys < (1 << (3 * W))), "padding")
    digits = np.zeros((W, len(keys)), np.uint8)
    dep = np.zeros(len(keys), np.int8)
    stack = np.zeros(len(keys), np.uint64)
    active = np.zeros(len(keys), np.uint32)
    ok = np.ones(len(keys), bool)
    for i in range(W):
        d = ((keys >> (3 * i)) & 7).astype(np.uint8)
        ok &= (d <= 4) & ((d < 3) | (dep > 0))
        col = np.where(d < 3, (i + 1) * (d > 0), stack & 31).astype(np.uint8)
        digits[i] = col
        active |= np.uint32(1) << col.astype(np.uint32)
        dep += d == 2
        dep -= d == 4
        ok &= dep <= W // 2
        stack = np.where(d == 2, (stack << 5) | (i + 1), np.where(d == 4, stack >> 5, stack))
    check(np.all(ok) & np.all(dep == 0), "malformed contact word")
    return digits, active & np.uint32(0xFFFFFFFE)


def audit(keys, g, seed):
    # This pass is independent of the generation and weakening of words.
    n = len(keys)
    check(
        W == 18 and keys.dtype == np.uint64 and g.dtype == np.int32 and g.shape == (4, n),
        "format",
    )
    check(
        0 < seed < n
        and keys[seed] == 1 << (3 * (W - 1))
        and keys[0] == 0
        and not g[:, 0].any()
        and 0 <= g.min()
        and g.max() < n,
        "seed and range",
    )
    fresh = W + 1
    for sl in parts(n, 32768, 1):
        check(np.all(keys[sl] > keys[sl.start - 1 : sl.stop - 1]), "unsorted")
        if sl.start % 6291456 == 1:
            tick("audit", sl.start)
        src, before = literal(keys[sl])
        first = src[0]
        last = src[-1]
        joined = src[1:].copy()
        for row in joined:
            row[((row == first) | (row == last)) & (row != 0)] = fresh
        merged = before & ~(
            (np.uint32(1) << first.astype(np.uint32)) | (np.uint32(1) << last.astype(np.uint32))
        )
        merged |= 1 << fresh
        for choice in range(4):
            target = keys[g[choice, sl]]
            live = target != 0
            required = merged if choice >= 2 else before
            if choice & 1:
                required = required | (1 << fresh)
            out = joined if choice >= 2 else src[1:]
            stack = np.zeros(len(target), np.uint64)
            observed = np.zeros(len(target), np.uint32)
            ok = np.ones(len(target), bool)
            for i in range(W):
                d = ((target >> (3 * i)) & 7).astype(np.uint8)
                if i == W - 1:
                    label = np.full(len(d), fresh if choice & 1 else 0, np.uint8)
                else:
                    label = out[i]
                ok &= ((d == 0) | (label != 0)) & ((d < 3) | ((stack & 31) == label))
                observed |= (d != 0).astype(np.uint32) << label.astype(np.uint32)
                stack = np.where(d == 2, (stack << 5) | label, np.where(d == 4, stack >> 5, stack))
            check(np.all(ok & (~live | (required == observed))), "invalid weakening")
    tick("all contacts checked")


def verify(g, x, seed, endpoint, cuts):
    """Certify K x >= x in ascending bands, where K = (I-E)^(-1) D."""
    n = g.shape[1]
    check(x.dtype == np.float32 and x.shape == (n,), "weight format")
    raw = x.view(np.uint32)
    check(raw[0] == 0 and raw[seed] > 0 and int(raw.max()) < (255 << 23), "weights")
    check(
        cuts.shape == (W + 1,)
        and cuts.dtype.kind in "iu"
        and cuts[0] == 1
        and cuts[-1] == n
        and (cuts[1:] >= cuts[:-1]).all(),
        "bands",
    )
    p, q = endpoint.numerator, endpoint.denominator
    # Each aligned term is below 2^40. Even the sum of three, times q,
    # is < 2^64. Shifts by +5 or more are underestimated if necessary.
    check(0 < q < p and (4 << 40) * p < (1 << 64), "coefficient range")
    margin = np.zeros(n, np.uint32)
    unit = np.uint64(10)

    def parts_of(ids):
        bits = raw[ids]
        e = (bits >> 23).astype(np.int16)
        m = (bits & 0x7FFFFF) | ((e != 0).astype(np.uint32) << 23)
        return m.astype(np.uint64) << unit, np.maximum(e, 1)

    for lo, hi in pairwise(cuts):
        for i in range(lo, hi, CHUNK):
            sl = slice(i, min(i + CHUNK, hi))
            check(
                np.all(g[0, sl] < lo) and np.all(g[2, sl] < lo),
                "a move without the new B site did not descend",
            )
            target, scale = parts_of(sl)

            def term(col, scale=scale, sl=sl):
                ix = g[col, sl]
                value, exponent = parts_of(ix)
                if col in (0, 2):
                    value += margin[ix]
                delta = exponent - scale
                right = np.clip(-delta, 0, 35).astype(np.uint64)
                left = np.clip(delta, 0, 5).astype(np.uint64)
                return (value >> right) << left

            acc = term(3) * q // p
            acc += term(1)
            acc += term(2)
            acc = acc * q // p
            acc += term(0)
            if np.any(acc < target):
                t = np.flatnonzero(acc < target)
                worst = t[np.argmax(target[t]-acc[t])]
                tick("failed",sl.start,len(t),int(worst),int(acc[worst]),int(target[worst]))
                raise ArithmeticError("insufficient lower weight")
            margin[sl] = np.minimum(acc - target, np.uint64(2**32 - 1))
    tick("integer rows verified", n - 1)


def trim(keys, g, seed, reps):
    """Remove vertices with no surviving exact predecessors except seed and sink.
    During this pass use one spare byte per contact word for scratch storage."""
    n = len(keys)
    check(keys.dtype == np.uint64 and int(keys[-1]) < 1 << 56, "packed keys")
    check(1 <= reps <= 8, "passes")
    pos = 7 if sys.byteorder == "little" else 0
    flags = keys.view(np.uint8)[pos::8]
    for k in range(reps):
        bit = 1 << k
        for sl in parts(n):
            sel = (flags[sl] & (bit >> 1)) != 0 if k else slice(None)
            for col in range(4):
                # The same OR is performed on every occurrence of a target.
                idx = g[col, sl][sel]
                flags[idx] |= bit
        flags[0] |= bit
        flags[seed] |= bit
    count = 0
    base = np.empty((n + 127) // 128, np.int32)
    for sl in parts(n, 1 << 18):
        keep = (flags[sl] & bit) != 0
        rank = np.cumsum(keep, dtype=np.int32)
        offset = rank[::128] - keep[::128]
        base[sl.start >> 7 : (sl.stop + 127) >> 7] = count + offset
        local = rank - np.repeat(offset, 128)[: len(rank)]
        flags[sl] = local * keep
        count += int(rank[-1])
    seed = int(base[seed >> 7]) + int(flags[seed]) - 1
    top = 0
    for sl in parts(n):
        sel = flags[sl] > 0
        stop = top + int(sel.sum())
        for col in range(4):
            x = g[col, sl][sel]
            loc = flags[x]
            g[col, top:stop] = np.where(loc > 0, base[x >> 7] + loc - 1, 0)
        top = stop
    check(top == count, "count")
    top = 0
    for sl in parts(n):
        live = keys[sl][flags[sl] > 0] & ((1 << 56) - 1)
        keys[top : top + len(live)] = live
        top += len(live)
    check(top == count, "filter")
    del flags, base
    keys.resize(top, refcheck=False)
    for col in range(1, 4):
        for sl in parts(top):
            start = col * top + sl.start
            g.reshape(-1)[start : start + (sl.stop - sl.start)] = g[col, sl].copy()
    g.resize((4, top), refcheck=False)
    tick("compact", n, top, seed)
    return seed


def shrink(keys):
    """Store only the low 32 bits per word while iterating on the first graph."""
    n = len(keys)
    starts = []
    high = []
    for sl in parts(n):
        x = keys[sl] >> 32
        j = np.flatnonzero(x[1:] != x[:-1]) + 1
        ix = np.concatenate(([0], j))
        starts.append(sl.start + ix)
        high.append(x[ix])
        keys.view(np.uint32)[sl] = keys[sl].astype(np.uint32)
    keys.resize((n + 1) // 2, refcheck=False)
    return np.concatenate(starts), np.concatenate(high)


def restore(keys, n, starts, high):
    keys.resize(n, refcheck=False)
    for sl in reversed(list(parts(n))):
        lo = keys.view(np.uint32)[sl].astype(np.uint64)
        pos = np.searchsorted(starts, np.arange(sl.start, sl.stop), side="right") - 1
        keys[sl] = lo | (high[pos] << 32)


def report(name, array):
    # For independent comparisons only. No fingerprint is trusted.
    digest = hashlib.sha256(memoryview(array).cast("B")).hexdigest()
    tick(name, digest)


def unpack(v, n):
    for sl in reversed(list(parts(n))):
        code = v.view(np.uint16)[sl].astype(np.uint32)
        v.view(np.uint32)[sl] = np.where(code == 0, 0, (code << 13) + (88 << 23))


def lower():
    keys = state_space(CUTOFF)
    g, seed = graph0(keys)
    seed = trim(keys, g, seed, 8)
    n = len(keys)
    thresholds = np.array([1 << (3 * j) for j in range(W)], dtype=np.uint64)
    cuts = np.append(np.searchsorted(keys, thresholds), n)
    data = shrink(keys)
    tick("shrink", n, len(data[0]))
    v = np.ones(n, np.float32)
    v[0] = 0
    v = power(g, seed, cuts, v, np.float32(1 / 2.994), 26)
    for pass_id in range(2):
        if pass_id:
            data = shrink(keys)
            v.resize(n, refcheck=False)
            unpack(v, n)
            v = power(g, seed, cuts, v, np.float32(1 / RATE), 32)
        for sl in parts(n):
            bits = v[sl].view(np.uint32).astype(np.int64)
            v.view(np.uint16)[sl] = ((bits - (88 << 23)).clip(0, 2**29-1) >> 13)
        v.resize((n + 1) // 2, refcheck=False)
        restore(keys, n, *data)
        del data
        tick("restored", len(keys))
        adapt(g, keys, v.view(np.uint16)[:n])
    audit(keys, g, seed)
    report("keys", keys)
    report("graph", g)
    del keys
    v.resize(n, refcheck=False)
    unpack(v, n)
    v = power(g, seed, cuts, v, np.float32(1 / RATE), 148, separate=True)
    verify(g, v, seed, RATE, cuts)
    report("weights", v)
    tick("peak RSS in KiB on Linux", resource.getrusage(resource.RUSAGE_SELF).ru_maxrss)
    return RATE


if __name__ == "__main__":
    print(json.dumps({"interval": [str(lower()), "3.6108"]}))
