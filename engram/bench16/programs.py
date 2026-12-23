"""Small bounded inputs allow exhaustive reference implementations."""
import itertools as it
import random
from collections import Counter
import json

PROGRAMS={}
COMMON="""Scrivi in Python 3.11+ la funzione solve(x). Rispondi solo con il codice completo, inclusi eventuali import. Non usare input/output. Moduli ammessi: math, bisect, itertools, collections, functools, operator, heapq, re, statistics, decimal, fractions. Restituisci dati JSON (tuple accettate come liste). Ci sono più chiamate indipendenti. Indici da zero. """


def task(spec,gen,edge,bug=None):
    def register(f):
        k=f.__name__.upper()
        q=COMMON+spec
        if bug:
            q+=" Correggi questa implementazione errata, anche riscrivendola:\n"+bug
        rng=random.Random(741+len(PROGRAMS))
        inputs=edge+[gen(rng) for _ in range(18)]
        data=json.loads(json.dumps(inputs))
        answers=[f(x) for x in inputs]
        PROGRAMS[k]=dict(group=k[:-2],kind="py",prompt=q,inputs=data,
                         expected=json.loads(json.dumps(answers)),fn=f,bug=bug)
        return f
    return register


def seq(r):
    return [r.randint(-4,6) for _ in range(r.randrange(2,15))]


def spans(r):
    return [[a,a+r.randint(1,6)] for a in r.choices(range(10),k=r.randint(2,10))]


def jobs(r):
    return [[a,b,r.randint(-2,9)] for a,b in spans(r)]


def graph(r):
    n=r.randint(3,8)
    return [n, r.sample(list(map(list,it.permutations(range(n),2))),r.randrange(n*2))]


@task("x contiene al massimo 10 lavori [inizio,fine,profitto], intervalli semiaperti. Scegli lavori disgiunti, massimizza profitto totale, poi minimizza numero di lavori, poi lista crescente di indici lessicograficamente minima. Ritorna [profitto,lista].",jobs,[[],[[1,4,8],[1,2,4],[2,4,4],[4,6,0]]])
def py01(x):
    def valid(p):
        return all(x[i][1]<=x[j][0] or x[i][0]>=x[j][1] for i,j in it.combinations(p,2))
    cost,_,p=min((-sum(x[i][2] for i in p),len(p),p) for k in range(len(x)+1)
                 for p in it.combinations(range(len(x)),k) if valid(p))
    return [-cost,p]


@task("x=[n,archi diretti [u,v]] con 1<=n<=8. Ritorna il numero esatto di ordinamenti topologici dei nodi 0..n-1, zero se ciclico. Archi ripetuti ammessi.",graph,[[1,[]],[4,[[0,1],[0,1],[2,3]]],[3,[[0,0]]]])
def py02(x):
    n,edges=x
    return sum(all(p.index(a)<p.index(b) for a,b in edges) for p in it.permutations(range(n)))


@task("x=[capacità,richieste]. Cache LRU vuota. Richiesta intera >=0: leggi, carica se assente e promuovi a più recente. Valore negativo -k-1: invalida chiave k senza contare hit o miss. Ritorna [hit,miss,chiavi dalla meno recente].",lambda r:[r.randrange(5),seq(r)],[[0,[1,1]],[2,[0,1,0,-1,2,3]]])
def py03(x):
    cap,requests=x
    d={}
    h=m=0
    for v in requests:
        if v<0:
            d.pop(-v-1,None)
            continue
        if v in d:
            h+=1
            del d[v]
        else:
            m+=1
        d[v]=1
        if len(d)>cap:
            del d[next(iter(d))]
    return [h,m,list(d)]


@task("x=[n,archi diretti [u,v]] con 1<=n<=8. Ritorna le componenti fortemente connesse, inclusi isolati. Ogni componente è una lista crescente di nodi, risultato in ordine lessicografico.",graph,[[4,[[0,1],[1,0],[1,2],[2,3]]],[2,[]]])
def py04(x):
    n,edges=x
    reach=[{i} for i in range(n)]
    for _ in range(n):
        for i,j in edges:
            reach[i]|=reach[j]
    return sorted(set(tuple(j for j in range(n) if j in reach[i] and i in reach[j]) for i in range(n)))


@task("x=[lista di massimo 14 interi,k]. Ritorna [lunghezza,inizio,fineEsclusa] del segmento contiguo non vuoto più corto con somma >=k, poi inizio minimo. Se impossibile null. Ammessi numeri negativi.",lambda r:[seq(r),r.randint(-3,12)],[[[],1],[[2,-1,2],3],[[-3,-1],-1]])
def py05(x):
    a,k=x
    return min(([j-i,i,j] for i in range(len(a)) for j in range(i+1,len(a)+1) if sum(a[i:j])>=k),default=None)


@task("x contiene fino a 10 intervalli semiaperti [a,b] di estremi interi 0<=a<b<=20. Ritorna [massima sovrapposizione,lista di tutti gli intervalli massimali dove si verifica], unendo gli adiacenti, in ordine. Per x vuoto [0,[]].",spans,[[],[[1,3],[3,5]],[[0,5],[1,2],[4,5]]])
def py06(x):
    if not x:return [0,[]]
    count=[sum(a<=t<b for a,b in x) for t in range(20)]
    peak=max(count)
    out=[]
    for t,c in enumerate(count):
        if c==peak:
            if out and out[-1][1]==t:out[-1][1]+=1
            else:out.append([t,t+1])
    return [peak,out]


@task("x=[lista prezzi,commissione]. Massimo profitto con al più due compravendite non sovrapposte, al massimo una azione per giorno, un giorno intero di pausa dopo ogni vendita prima di ricomprare. Fee per vendita. Indica solo il profitto, anche zero. Al massimo 14 giorni.",lambda r:[[abs(i) for i in seq(r)],r.randrange(4)],[[[],3],[[1,5,1,7],0],[[1,8,2,1,9],1]])
def py07(x):
    a,fee=x
    def best(i,k):
        if not k:return 0
        return max([0]+[a[s]-a[b]-fee+best(s+2,k-1) for b,s in it.combinations(range(i,len(a)),2)])
    return best(0,2)


@task("x è un array di massimo 14 interi. Per ogni posizione i restituisci la distanza circolare in avanti dal primo valore strettamente maggiore di x[i], zero se assente.",seq,[[],[1,1,1],[5,1,2,2,3]])
def py08(x):
    n=len(x)
    return [next((d for d in range(1,n) if x[(i+d)%n]>v),0) for i,v in enumerate(x)]


@task("x=[monete,totale] con al massimo 9 monete positive anche duplicate e totale >=0. Ogni posizione si usa al massimo una volta. Ritorna la lista crescente di valori di lunghezza minima con somma esatta, poi lessicograficamente minima, oppure null.",lambda r:[[r.randint(1,9) for _ in range(9)],r.randint(0,35)],[[[],0],[[2,2,3],4],[[1,3,2,2],4]])
def py09(x):
    a,s=x
    return next((p for k in range(len(a)+1) for p in it.combinations(sorted(a),k) if sum(p)==s),None)


@task("x=[n,archi diretti [u,v]], 1<=n<=8. Ritorna [distanza minima,numero di cammini minimi distinti] da 0 a n-1. Ogni arco costa 1, duplicati contano una volta. Se impossibile [-1,0].",graph,[[1,[]],[4,[[0,1],[0,1],[0,2],[1,3],[2,3]]]])
def py10(x):
    n,edges=x
    d=[-1]*n
    ways=[0]*n
    d[0]=0
    ways[0]=1
    for depth in range(n):
        for i,j in set(map(tuple,edges)):
            if d[i]==depth and d[j] in (-1,depth+1):
                d[j]=depth+1
                ways[j]+=ways[i]
    return [d[-1],ways[-1]]


def pair(r):
    return [''.join(r.choices("abca",k=r.randrange(9))) for _ in range(2)]


@task("x è una coppia di stringhe di massimo 9 lettere minuscole. Ritorna la sottosequenza comune più lunga (non necessariamente contigua), a parità scegli la stringa lessicograficamente minima.",pair,[["abc","bac"],["","a"],["aab","aba"]])
def py11(x):
    a,b=x
    def sub(p):
        t=iter(b)
        return all(v in t for v in p)
    return min((''.join(p) for k in range(len(a)+1) for p in it.combinations(a,k) if sub(p)),key=lambda t:(-len(t),t))


@task("x=[testo,richiesta], stringhe di massimo 10 lettere minuscole. Ritorna la sottostringa contigua più corta che copre tutte le lettere richieste con molteplicità, poi la più a sinistra. Richiesta vuota => stringa vuota, impossibile => null.",pair,[["baacaba","aab"],["",""],["aa","aaa"]])
def py12(x):
    a,b=x
    for k in range(len(a)+1):
        for i in range(len(a)-k+1):
            t=a[i:i+k]
            if not (Counter(b)-Counter(t)):return t


@task("x=[budget,pesi] con budget non negativo e pesi interi positivi. Ripartisci il budget intero in proporzione ai pesi, prima per difetto poi assegna una unità a ciascuno dei maggiori resti fino a esaurimento, a parità indice minore. Ritorna lista in ordine originale. Evita float.",lambda r:[r.randrange(100),[r.randint(1,8) for _ in range(7)]],[[2,[1,1,1]],[10**18+3,[10,20,3]]])
def py13(x):
    b,w=x
    a=[b*i//sum(w) for i in w]
    for i in sorted(range(len(w)),key=lambda i:-(b*w[i]%sum(w)))[:b-sum(a)]:a[i]+=1
    return a


@task("x è una sequenza di movimenti di magazzino. Positivo crea lotto di quella quantità, negativo consuma FIFO. Registra eventuale domanda insoddisfatta senza riportarla sui lotti futuri. Ignora zero. Ritorna [totale insoddisfatto,lista di [indice originale lotto,quantità residua] in ordine FIFO].",seq,[[],[-3,2,4,-3],[2,-2,0]])
def py14(x):
    lost=0
    a=[]
    for i,v in enumerate(x):
        if v>0:a.append([i,v])
        while v<0 and a:
            take=min(a[0][1],-v)
            a[0][1]-=take
            v+=take
            if not a[0][1]:a.pop(0)
        lost+=max(0,-v)
    return [lost,a]


@task("x contiene triple [id,rev,valore]. Per ogni id vale la revisione maggiore, a parità prevale l'ultima occorrenza. Se il valore vincente è negativo il record è cancellato. Ritorna coppie [id,valore] ordinate per id.",jobs,[[],[[1,5,7],[1,5,-1],[1,2,9]]])
def py15(x):
    d={}
    for i,(k,r,v) in enumerate(x):
        d[k]=max(d.get(k,(r,i,v)),(r,i,v))
    return [[k,d[k][-1]] for k in sorted(d) if d[k][-1]>=0]


@task("x contiene intervalli di prenotazione [inizio,fine) con fine>inizio. Assegna sale numerate da zero in ordine di inizio poi indice originale. Usa sempre il numero minimo libero. Ritorna i numeri sala nell'ordine originale.",spans,[[],[[2,4],[0,3],[0,2],[3,5]]])
def py16(x):
    end=[]
    out=[0]*len(x)
    for i in sorted(range(len(x)),key=lambda i:x[i][0]):
        j=next((k for k,t in enumerate(end) if t<=x[i][0]),len(end))
        end[j:j+1]=[x[i][1]]
        out[i]=j
    return out


@task("x è una lista di massimo 14 interi. Conta i modi per dividerla in due sottoinsiemi di indici complementari NON vuoti con stessa somma. Scambiare i due non crea un nuovo modo. Ritorna un intero.",seq,[[],[0,0,0],[-2,2,-1,1]])
def py17(x):
    return sum(sum(c)*2==sum(x) for i in range(1,len(x)) for c in it.combinations(x,i))//2


@task("x=[testo,pattern] di massimo 9 caratteri. Pattern con ? per una lettera e * per zero o più. Ritorna il NUMERO di assegnazioni di lunghezze ai singoli asterischi che producono un match completo. Asterischi adiacenti distinti.",lambda r:[pair(r)[0],''.join(r.choices("ab?*",k=6))],[["aa","**"],["","**"],["ab","*?*"]])
def py18(x):
    a,b=x
    def f(i,j):
        if j==len(b):return int(i==len(a))
        if b[j]=='*':return sum(f(k,j+1) for k in range(i,len(a)+1))
        return f(i+1,j+1) if i<len(a) and b[j] in ('?',a[i]) else 0
    return f(0,0)


@task("x=[elenco di massimo 9 pesi,capacità positiva]. Pesi positivi. Ritorna il numero minimo di contenitori di capacità indicata per caricare tutto senza spezzare oggetti, -1 se impossibile.",lambda r:[[r.randint(1,9) for _ in range(8)],10],[[[],2],[[6,5,3,2,2,2],10],[[11],10]])
def py19(x):
    a,c=x
    if max(a,default=0)>c:return -1
    def f(todo,bins):
        if not todo:return len(bins)
        w=todo[-1]
        return min([f(todo[:-1],bins+[w])]+[f(todo[:-1],bins[:i]+[t+w]+bins[i+1:]) for i,t in enumerate(bins) if t+w<=c])
    return f(sorted(a),[])


@task("x è una lista di massimo 14 interi. Ritorna [massima somma di un sottoinsieme di indici non adiacenti su un anello,numero di sottoinsiemi ottimi]. Insieme vuoto ammesso, un singolo elemento non è adiacente a sé.",seq,[[],[0],[1,1],[3,0,3,0]])
def py20(x):
    n=len(x)
    sums=Counter(sum(x[i] for i in range(n) if mask>>i&1) for mask in range(1<<n)
                 if not mask&(mask<<1) and not(n>1 and mask&1 and mask>>(n-1)))
    return [max(sums),sums[max(sums)]]

@task("x è una lista di intervalli [a,b) con a<b. Ritorna l'unione ordinata, fondendo anche gli adiacenti.",spans,[[],[[1,8],[2,3],[8,9]]],"""def solve(x):
    out=[]
    for a,b in sorted(x):
        if out and a<out[-1][1]: out[-1][1]=b
        else: out.append([a,b])
    return out""")
def db01(x):
    out=[]
    for a,b in sorted(x):
        if out and a<=out[-1][1]:out[-1][1]=max(out[-1][1],b)
        else:out.append([a,b])
    return out


@task("x=[lista,k] interi anche negativi. Conta i segmenti contigui non vuoti con somma k.",lambda r:[seq(r),r.randint(-2,4)],[[[0,0],0],[[],1]],"""def solve(x):
    a,k=x
    seen={0}
    s=n=0
    for v in a:
        s+=v
        seen.add(s)
        n+=s-k in seen
    return n""")
def db02(x):
    a,k=x
    return sum(sum(a[i:j])==k for i in range(len(a)) for j in range(i+1,len(a)+1))


@task("x contiene prezzi firmati in centesimi. Aggiungi 22% per riga arrotondando il risultato al centesimo più vicino, metà lontano da zero. Ritorna somma intera.",seq,[[25],[75,-25],[-25],[10**17+25]],"""def solve(x):
    return round(sum(x)*1.22)""")
def db03(x):
    return sum((1 if v>=0 else -1)*((122*abs(v)+50)//100) for v in x)


@task("x=[testo,pattern]. Restituisci tutti gli indici di inizio delle occorrenze letterali anche sovrapposte, pattern vuoto corrisponde anche alla fine.",pair,[["aaaa","aa"],["abc",""]],"""def solve(x):
    import re
    return [m.start() for m in re.finditer(x[1],x[0])]""")
def db04(x):
    return [i for i in range(len(x[0])+1) if x[0].startswith(x[1],i)]


@task("x contiene [istante,id,delta]. Ogni id va elaborato una volta, scegliendo il minimo istante e poi la prima occorrenza originale. Ritorna somma delta.",jobs,[[[3,1,7],[1,1,-1],[1,1,4]]],"""def solve(x):
    return sum({i:d for t,i,d in sorted(x)}.values())""")
def db05(x):
    d={}
    for t,i,v in sorted(x,key=lambda p:p[0]):d.setdefault(i,v)
    return sum(d.values())


@task("x=[n,archi diretti]. Ritorna booleano che indica se esiste un ciclo, anche disconnesso o un autoarco.",graph,[[4,[[0,1],[0,2],[1,2]]],[3,[[1,2],[2,1]]]],"""def solve(x):
    seen=set()
    def f(i):
        if i in seen: return True
        seen.add(i)
        return any(f(b) for a,b in x[1] if a==i)
    return f(0)""")
def db06(x):
    n,e=x
    left=set(range(n))
    while left:
        roots=left-{b for a,b in e if a in left}
        if not roots:return True
        left-=roots
    return False


@task("x=[lista,k] con k>=1. Per ogni finestra completa di lunghezza k e passo 1, indica la mediana inferiore (per k pari il minore dei due centrali).",lambda r:[seq(r),r.randint(1,7)],[[[1,2,2,3],2],[[1],2]],"""def solve(x):
    a,k=x
    return [sorted(a[i:i+k])[k//2] for i in range(len(a)-k)]""")
def db07(x):
    a,k=x
    return [sorted(a[i:i+k])[(k-1)//2] for i in range(len(a)-k+1)]


@task("x=[intervalli A,intervalli B]. Ogni intervallo [a,b) rappresenta interi. Restituisci quanti interi distinti sono nella copertura di A e non in quella di B.",lambda r:[spans(r),spans(r)],[[[[0,3],[1,5]],[[2,4]]],[[],[]]],"""def solve(x):
    a,b=x
    return sum(j-i for i,j in a)-sum(j-i for i,j in b)""")
def db08(x):
    def cover(s):return {i for a,b in s for i in range(a,b)}
    return len(cover(x[0])-cover(x[1]))


@task("x=[lista,spostamento]. Ruota a destra, spostamento negativo ruota a sinistra. Lista anche vuota.",lambda r:[seq(r),r.randint(-30,30)],[[[],0],[[1,2,3],8]],"""def solve(x):
    a,k=x
    return a[-k:]+a[:-k]""")
def db09(x):
    a,k=x
    return [a[(i-k)%len(a)] for i in range(len(a))]


@task("x contiene movimenti interi in ordine temporale. Partendo da saldo zero restituisci [saldo finale, massima perdita da un picco precedente], incluso il saldo iniziale. Perdita non negativa.",seq,[[],[-5,2],[3,4,-2,7]],"""def solve(x):
    from itertools import accumulate
    b=list(accumulate(x))
    return [sum(x),max(b)-min(b)]""")
def db10(x):
    b=list(it.accumulate(x,initial=0))
    return [b[-1],max(max(b[:i+1])-v for i,v in enumerate(b))]


@task("x=[n,archi NON diretti]. Restituisci la lista ordinata dei ponti come coppie [min,max]. Multigrafo: archi paralleli distinti, autoarchi possibili. n<=8.",graph,[[3,[[0,1],[1,0],[1,2]]],[3,[[0,1],[1,2],[2,0]]]],"""def solve(x):
    n,e=x
    return sorted([sorted(p) for p in e if sum(p[0] in q for q in e)==1])""")
def db11(x):
    n,e=x
    out=[]
    for i,(a,b) in enumerate(e):
        reach={a}
        for _ in range(n):
            for j,(u,v) in enumerate(e):
                if i!=j and (u in reach or v in reach):reach.update((u,v))
        if b not in reach:out.append(sorted([a,b]))
    return sorted(out)


@task("x=[lista,k]. Per ciascun indice i conta quanti valori precedenti sono strettamente maggiori di x[i] e distano al massimo k posizioni.",lambda r:[seq(r),r.randrange(5)],[[[2,2,1,0],1]],"""def solve(x):
    a,k=x
    return [sum(t>=v for t in a[i-k:i]) for i,v in enumerate(a)]""")
def db12(x):
    a,k=x
    return [sum(t>v for t in a[max(0,i-k):i]) for i,v in enumerate(a)]


@task("x è una lista di interi. Restituisci il prodotto di tutti gli altri elementi per ogni posizione. Prodotto vuoto 1.",seq,[[0,5],[0,0,1],[7]],"""def solve(x):
    import math
    return [math.prod(x)//v if v else 0 for v in x]""")
def db13(x):
    import math
    return [math.prod(x[:i]+x[i+1:]) for i in range(len(x))]


@task("x=[lista,k] interi. Numero di coppie di indici i<j con somma k, contando molteplicità.",lambda r:[seq(r),r.randrange(6)],[[[1,1,1,1],2]],"""def solve(x):
    a,k=x
    return sum(k-v in a for v in a)//2""")
def db14(x):
    return sum(i+j==x[1] for i,j in it.combinations(x[0],2))


@task("x è una lista di interi. Ritorna [massima lunghezza di una sottosequenza strettamente crescente,numero di modi per ottenerla distinguendo gli indici]. Lista vuota [0,1].",seq,[[],[1,1,2,2]],"""def solve(x):
    d=[1]*len(x)
    for i,v in enumerate(x):
        for j in range(i):
            if x[j]<=v:d[i]=max(d[i],d[j]+1)
    return [max(d),d.count(max(d))]""")
def db15(x):
    for k in range(len(x),-1,-1):
        count=sum(list(p)==sorted(set(p)) for p in it.combinations(x,k))
        if count:return [k,count]
