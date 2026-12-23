"""Frozen questions. First spelling is canonical for teacher forcing."""
CASES={}

def group(code,template,rows):
    for line in rows.strip().splitlines():
        clue,answers=line.split("=")
        key=f"{code}{1+sum(c['group']==code for c in CASES.values()):03}"
        CASES[key]=dict(group=code,question=template.format(clue),answers=answers.split("|"))

group("EN","What is the capital city of {}?", """
Burkina Faso=Ouagadougou
Kyrgyzstan=Bishkek
Tajikistan=Dushanbe
Turkmenistan=Ashgabat|Ashkhabad
Bhutan=Thimphu
Brunei=Bandar Seri Begawan
Malawi=Lilongwe
Eritrea=Asmara
the Marshall Islands=Majuro
Palau=Ngerulmud
Micronesia (Federated States)=Palikir
Vanuatu=Port Vila|Port-Vila
Suriname=Paramaribo
Belize=Belmopan
Benin (official capital)=Porto-Novo|Porto Novo
the Comoros=Moroni
Mauritania=Nouakchott
Burundi (political capital since 2019)=Gitega
Madagascar=Antananarivo
the Solomon Islands=Honiara
""")
group("EN","What is the ISO 3166-1 alpha-3 country code for {}?", """
Algeria=DZA
Chad=TCD
Côte d'Ivoire=CIV
Croatia=HRV
Cambodia=KHM
Switzerland=CHE
Germany=DEU
Greece=GRC
Iceland=ISL
Armenia=ARM
Lebanon=LBN
Mauritius=MUS
North Macedonia=MKD
Paraguay=PRY
Slovenia=SVN
South Africa=ZAF
Sri Lanka=LKA
Timor-Leste=TLS
Vietnam=VNM
Zimbabwe=ZWE
""")
group("EN","Which chemical element has atomic number {}? Give its English name.", """
21=Scandium
23=Vanadium
31=Gallium
34=Selenium
37=Rubidium
40=Zirconium
43=Technetium
46=Palladium
49=Indium
52=Tellurium
55=Caesium|Cesium
59=Praseodymium
62=Samarium
65=Terbium
68=Erbium
71=Lutetium
73=Tantalum
76=Osmium
81=Thallium
85=Astatine
""")
group("EN","Who wrote the novel {}?", """
The Master and Margarita=Mikhail Bulgakov|Bulgakov
The Man Without Qualities=Robert Musil|Musil
The Tin Drum=Günter Grass|Grass
The Book of Laughter and Forgetting=Milan Kundera|Kundera
The Leopard (Il Gattopardo)=Giuseppe Tomasi di Lampedusa|Tomasi di Lampedusa
The Radetzky March=Joseph Roth
The Death of Artemio Cruz=Carlos Fuentes|Fuentes
The Feast of the Goat=Mario Vargas Llosa|Vargas Llosa
The Invention of Morel=Adolfo Bioy Casares|Bioy Casares
The Hour of the Star=Clarice Lispector|Lispector
The Remains of the Day=Kazuo Ishiguro|Ishiguro
The Left Hand of Darkness=Ursula K. Le Guin|Ursula Le Guin|Le Guin
The Dispossessed=Ursula K. Le Guin|Ursula Le Guin|Le Guin
The Man in the High Castle=Philip K. Dick|Philip K Dick
A Canticle for Leibowitz=Walter M. Miller Jr.|Walter Miller Jr|Walter M. Miller
The Lathe of Heaven=Ursula K. Le Guin|Ursula Le Guin|Le Guin
The Castle (Das Schloss)=Franz Kafka|Kafka
Things Fall Apart=Chinua Achebe|Achebe
The Famished Road=Ben Okri|Okri
The Blind Assassin=Margaret Atwood|Atwood
""")
group("EN","Which natural satellite of {}?", """
Saturn has a prominent equatorial ridge and strongly contrasting bright and dark hemispheres=Iapetus
Saturn has active water-ice jets near its south pole=Enceladus
Saturn has the enormous Herschel impact crater=Mimas
Saturn is its largest moon after Titan=Rhea
Saturn has stable surface lakes of hydrocarbons=Titan
Jupiter contains the Valhalla multi-ring impact basin=Callisto
Jupiter is the largest moon in the Solar System=Ganymede
Jupiter is the most volcanically active body in the Solar System=Io
Jupiter is the smallest of the four Galilean moons=Europa
Jupiter is the largest of its four inner moons inside Io's orbit=Amalthea
Uranus contains the massive cliff Verona Rupes=Miranda
Uranus is the largest by diameter=Titania
Uranus is the outermost of its five major moons=Oberon
Uranus is the darkest of its five major moons=Umbriel
Neptune is the largest and orbits in retrograde motion=Triton
Neptune was discovered by Gerard Kuiper in 1949=Nereid
Mars is the larger of its two moons=Phobos
Mars is the outermost of its two moons=Deimos
Pluto is the largest by diameter=Charon
Pluto is the outermost of its five moons=Hydra
""")
group("EN","What is the special name of the SI {}? Give the unit name, not the symbol.", """
unit of catalytic activity=katal
unit of absorbed dose of ionizing radiation=gray
unit of equivalent dose of ionizing radiation=sievert
unit of activity of a radionuclide=becquerel
unit of electric conductance=siemens
unit of magnetic flux=weber
unit of inductance=henry
unit of illuminance=lux
unit of luminous flux=lumen
unit of magnetic flux density=tesla
unit of capacitance=farad
unit of solid angle=steradian
unit of plane angle=radian
unit of electric charge=coulomb
unit of electric potential difference=volt
unit of electrical resistance=ohm
unit of pressure=pascal
unit of power=watt
unit of frequency=hertz
unit of energy=joule
""")
group("IT","Qual è la sigla automobilistica di due lettere della provincia di {}?", """
Caltanissetta=CL
Crotone=KR
Vibo Valentia=VV
Verbano-Cusio-Ossola=VB
Barletta-Andria-Trani=BT
Fermo=FM
Monza e della Brianza=MB
Forlì-Cesena=FC
Pesaro e Urbino=PU
Ascoli Piceno=AP
Macerata=MC
Isernia=IS
Campobasso=CB
Rovigo=RO
Belluno=BL
Pordenone=PN
Piacenza=PC
Reggio Emilia=RE
Vercelli=VC
Biella=BI
""")
group("IT","Chi ha scritto il romanzo «{}»?", """
La coscienza di Zeno=Italo Svevo|Svevo|Ettore Schmitz
Il fu Mattia Pascal=Luigi Pirandello|Pirandello
La luna e i falò=Cesare Pavese|Pavese
Il giardino dei Finzi-Contini=Giorgio Bassani|Bassani
Lessico famigliare=Natalia Ginzburg|Ginzburg
L'isola di Arturo=Elsa Morante|Morante
Il deserto dei Tartari=Dino Buzzati|Buzzati
Il giorno della civetta=Leonardo Sciascia|Sciascia
Gli indifferenti=Alberto Moravia|Moravia
Conversazione in Sicilia=Elio Vittorini|Vittorini
Fontamara=Ignazio Silone|Silone
Il sentiero dei nidi di ragno=Italo Calvino|Calvino
Il mulino del Po=Riccardo Bacchelli|Bacchelli
La cognizione del dolore=Carlo Emilio Gadda|Gadda
La Storia (pubblicato nel 1974)=Elsa Morante|Morante
Il piacere=Gabriele D'Annunzio|D'Annunzio
I Viceré=Federico De Roberto|De Roberto
Canne al vento=Grazia Deledda|Deledda
Il conformista=Alberto Moravia|Moravia
La ragazza di Bube=Carlo Cassola|Cassola
""")
group("IT","Chi compose la musica dell'opera lirica «{}»?", """
La forza del destino=Giuseppe Verdi|Verdi
La fanciulla del West=Giacomo Puccini|Puccini
Norma=Vincenzo Bellini|Bellini
L'elisir d'amore=Gaetano Donizetti|Donizetti
Cavalleria rusticana=Pietro Mascagni|Mascagni
Pagliacci=Ruggero Leoncavallo|Leoncavallo
Andrea Chénier=Umberto Giordano|Giordano
La Gioconda (1876)=Amilcare Ponchielli|Ponchielli
Mefistofele=Arrigo Boito|Boito
Adriana Lecouvreur=Francesco Cilea|Cilea
La Wally=Alfredo Catalani|Catalani
La serva padrona (1733)=Giovanni Battista Pergolesi|Pergolesi
Il matrimonio segreto=Domenico Cimarosa|Cimarosa
Il viaggio a Reims=Gioachino Rossini|Gioacchino Rossini|Rossini
Don Giovanni (1787)=Wolfgang Amadeus Mozart|Mozart
Il franco cacciatore=Carl Maria von Weber|Weber
La sposa venduta=Bedřich Smetana|Smetana
Il principe Igor=Aleksandr Borodin|Alexander Borodin|Borodin
Il gallo d'oro=Nikolaj Rimskij-Korsakov|Rimsky-Korsakov|Rimskij-Korsakov|Nikolai Rimsky-Korsakov
Il castello del principe Barbablù=Béla Bartók|Bartók
""")
group("CAD","In Blender's bmesh.ops module, which operator {}? Give its bare Python identifier.", """
constructs the convex hull of input geometry=convex_hull
merges nearby vertices within a distance threshold using the remove-doubles operation=remove_doubles
cuts geometry along a plane with optional clearing of either side=bisect_plane
connects two edge loops with faces using the bridge operation=bridge_loops
recalculates face normals for a consistent orientation=recalc_face_normals
creates faces or edges depending on the input context=contextual_create
performs the discrete extrusion of individual faces=extrude_discrete_faces
performs a limited dissolve using an angle threshold=dissolve_limit
creates a UV sphere primitive=create_uvsphere
triangulates polygon faces=triangulate
""")
group("CAD","In Blender 4.x bpy.ops.mesh, which operator {}? Give its bare Python name.", """
adds an icosphere primitive=primitive_ico_sphere_add
adds the Suzanne primitive=primitive_monkey_add
performs knife projection=knife_project
selects non-manifold geometry=select_non_manifold
selects faces using a vertex-count comparison=select_face_by_sides
runs the Tris to Quads conversion=tris_convert_to_quads
implements the Fill Holes command=fill_holes
performs a Boolean intersection operation in Edit Mode=intersect_boolean
marks or clears UV seams=mark_seam
selects the shortest path between selected elements using the Shortest Path Select operator=shortest_path_select
""")
group("CAD","Which OpenSCAD built-in module {}? Give only the identifier.", """
sweeps a 2D profile around the Z axis=rotate_extrude
extrudes a 2D profile with optional twist along the height=linear_extrude
computes the Minkowski sum of child geometries=minkowski
forms the convex hull of its children=hull
projects 3D geometry into 2D with an optional cut parameter=projection
applies a user-supplied affine transformation matrix=multmatrix
keeps only the common volume of all child objects=intersection
subtracts all subsequent children from the first child=difference
reflects geometry about a plane specified by its normal=mirror
expands or contracts a two-dimensional outline by a given distance=offset
""")
group("CAD","In Three.js, which class {}? Give the class name without THREE.", """
casts rays to test intersections with objects=Raycaster
represents a Catmull-Rom spline in three dimensions=CatmullRomCurve3
constructs geometry by revolving a profile around the Y axis=LatheGeometry
creates tubular geometry along a 3D curve=TubeGeometry
renders many copies of one mesh with individual transformation matrices using instancing=InstancedMesh
stores a four-by-four matrix=Matrix4
represents the viewing frustum with six planes=Frustum
represents a 3D axis-aligned bounding box=Box3
is a camera with a perspective projection=PerspectiveCamera
constructs a wireframe-like geometry that selects edges using a threshold angle=EdgesGeometry
""")
group("CAD","Which C++20 standard library type {}? Include std:: and omit template arguments.", """
provides a non-owning view of a contiguous sequence of objects=std::span
is the joinable thread class with automatic stop request and join on destruction=std::jthread
represents a cooperative stop request observer=std::stop_token
is a reusable synchronization barrier with completion phases=std::barrier
is a single-use downward counter for thread synchronization=std::latch
provides atomic operations on an existing non-atomic object by reference=std::atomic_ref
captures file name and line number via its current static member function=std::source_location
is the enum class describing byte order=std::endian
is the narrow-character synchronized output stream alias=std::osyncstream
is the semaphore class template parameterized by LeastMaxValue=std::counting_semaphore
""")
group("CAD","In core Vulkan 1.0, which command {}? Give the exact vk identifier.", """
submits command buffers to a queue=vkQueueSubmit
maps device memory into application address space=vkMapMemory
flushes non-coherent mapped ranges to the device domain=vkFlushMappedMemoryRanges
records indexed drawing without indirect arguments=vkCmdDrawIndexed
records a pipeline barrier=vkCmdPipelineBarrier
binds descriptor sets while recording commands=vkCmdBindDescriptorSets
creates one or more graphics pipelines=vkCreateGraphicsPipelines
allocates descriptor sets from a pool=vkAllocateDescriptorSets
resets every command buffer allocated from a command pool by resetting the pool=vkResetCommandPool
waits for one or more fences=vkWaitForFences
""")
group("ICT","In Python 3.11, quale identificatore della libreria standard {}? Solo il nome senza modulo.", """
in contextlib garantisce la chiamata ad aclose su un generatore asincrono in uscita dal contesto=aclosing
in functools converte un comparatore in una funzione chiave per sorted=cmp_to_key
in itertools restituisce coppie adiacenti sovrapposte=pairwise
in itertools restituisce tutte le combinazioni con ripetizione=combinations_with_replacement
in contextlib gestisce una pila dinamica di context manager anche asincroni=AsyncExitStack
in inspect recupera un attributo senza attivare il protocollo dei descrittori=getattr_static
in asyncio esegue una funzione bloccante in un thread propagando il contesto corrente=to_thread
in functools implementa il dispatch generico per metodi in base al primo argomento diverso da self o cls=singledispatchmethod
in os restituisce un oggetto bytes leggendo da un file descriptor con offset senza spostare il cursore=pread
in shutil restituisce lo spazio totale, usato e libero di un filesystem=disk_usage
in statistics calcola la mediana inferiore=median_low
in bisect trova il punto di inserimento a sinistra degli elementi uguali=bisect_left
""")
group("ICT","Quale funzione PostgreSQL {}? Solo identificatore minuscolo.", """
restituisce la dimensione totale di una tabella con indici e TOAST=pg_total_relation_size
restituisce la dimensione degli indici di una tabella nel loro insieme=pg_indexes_size
acquisisce un advisory lock esclusivo di transazione senza attendere=pg_try_advisory_xact_lock
rilascia tutti gli advisory lock di sessione del processo corrente=pg_advisory_unlock_all
restituisce i PID che bloccano un backend specificato=pg_blocking_pids
annulla la query di un backend senza terminarne la sessione=pg_cancel_backend
restituisce true se il server è in recovery=pg_is_in_recovery
forza il passaggio a un nuovo segmento WAL=pg_switch_wal
calcola la differenza in byte tra due posizioni WAL=pg_wal_lsn_diff
espande un array JSONB in righe di valori JSONB=jsonb_array_elements
genera una serie di valori tra due estremi con passo configurabile=generate_series
in una finestra restituisce il rango senza salti fra gruppi di pari=dense_rank
""")
group("ICT","Su Linux, quale interfaccia C {}? Rispondi con il solo nome minuscolo.", """
crea un file anonimo volatile con flag MFD_ALLOW_SEALING=memfd_create
crea un timer rappresentato da un file descriptor=timerfd_create
crea un contatore notificabile via descrittore con flag EFD_SEMAPHORE=eventfd
crea un'istanza epoll accettando il flag EPOLL_CLOEXEC=epoll_create1
restituisce un file descriptor riferito a un processo a partire dal PID con la syscall introdotta nel kernel 5.3=pidfd_open
aggiunge un watch inotify per un percorso=inotify_add_watch
crea una coppia di socket già connessi=socketpair
legge da un file descriptor in più buffer con la variante vettoriale di read=readv
duplica un descrittore su un numero scelto con flag O_CLOEXEC=dup3
crea una pipe accettando il flag O_NONBLOCK=pipe2
restituisce l'ID del thread chiamante assegnato dal kernel=gettid
interroga il nome del sistema, la release del kernel e la macchina tramite struct utsname=uname
""")
group("ICT","Qual è il numero decimale {}? Solo il numero.", """
della porta TCP predefinita del server PostgreSQL=5432
della porta TCP standard di LDAP su TLS implicito=636
della porta TCP assegnata a IMAP su TLS implicito=993
della porta UDP standard del protocollo NTP=123
della porta TCP di ascolto standard di BGP=179
della porta UDP predefinita per le richieste a un agente SNMP=161
del protocollo IP assegnato a OSPF=89
del protocollo IP assegnato a GRE=47
del protocollo IP assegnato a SCTP=132
del protocollo IP assegnato a ICMPv6=58
della porta TCP predefinita di un server Redis=6379
della porta TCP predefinita dell'interfaccia web di Proxmox VE=8006
""")
group("ICT","In Proxmox VE 8, quale comando {}? Fornisci solo il nome del programma, senza opzioni o sottocomandi.", """
gestisce le VM QEMU da riga di comando con i sottocomandi start e stop=qm
gestisce i container LXC tramite il sottocomando enter=pct
gestisce le risorse di storage con il sottocomando status=pvesm
gestisce il cluster Corosync con i sottocomandi create e add=pvecm
crea gli archivi di backup per VM e container dalla CLI=vzdump
ripristina un archivio di backup di una VM QEMU da riga di comando=qmrestore
gestisce utenti e permessi con il sottocomando acl=pveum
permette di interrogare localmente l'API con il sottocomando get=pvesh
stampa le versioni dei pacchetti PVE con il flag -v=pveversion
gestisce i dischi replicati tramite i job di storage replication con il sottocomando status=pvesr
gestisce le risorse ad alta disponibilità con il sottocomando status=ha-manager
gestisce i nodi locali con il sottocomando cert info=pvenode
""")

# Every block of 10 questions contributes two chat pairs. Nested selection.
KEYS=list(CASES)
CHAT=set(KEYS[::5])
SHORT=[]
for category,count,paired in [("EN",16,3),("IT",8,1),("CAD",8,2),("ICT",8,2)]:
    for mode,n in [(True,paired),(False,count-paired)]:
        pool=[k for k in KEYS if k.startswith(category) and (k in CHAT)==mode]
        SHORT.extend(pool[(2*i+1)*len(pool)//(2*n)] for i in range(n))
SHORT=[k for k in KEYS if k in SHORT]
assert len(CASES)==300 and len(CHAT)==60 and len(SHORT)==40 and len(CHAT.intersection(SHORT))==8
