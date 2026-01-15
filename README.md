# Simulation de Tissu GPU (Lab 4)

## main.py
- `lignes 1-13`: Importe le rendu, GPU, math, modules maison, et active ImGui de manière conditionnelle lorsque disponible.
- `lignes 16-58`: `SimApp.__init__` construit la RenderCanvas, obtient un adapter haute performance, configure le swap chain, instancie la caméra et le tissu, charge la géométrie de la sphère dans des buffers GPU, met en cache les paramètres de simulation, alloue le buffer uniforme partagé de la caméra et enregistre les gestionnaires d’événements globaux.
- `lignes 60-90`: `create_sphere_pipeline` embarque du WGSL, crée le shader module, monte les bind groups camera/model et définit le render pipeline dédié au maillage de collision.
- `lignes 92-96`: `handle_event` met à jour l’aspect ratio lors d’un resize et transmet chaque événement au contrôleur d’orbite de la caméra.
- `lignes 98-155`: `loop` recentre la caméra sur le collider, pousse les matrices caméra (98-109), applique le découpage temporel et envoie les paramètres au tissu (111-124), lance les compute pipelines pour chaque sous-étape (126-127), met à jour le buffer uniforme du collider (129-134) puis exécute le render pass combinant tissu et sphère (136-155).
- `lignes 157-162`: `run` demande un dessin continu et démarre la boucle d’événements lorsque le script est lancé directement.

## Cloth.py
- `lignes 1-12`: Le constructeur capture device, résolution, nombre de sommets, spacing, et la taille du bloc de paramètres.
- `lignes 14-40`: Génère des positions centrées, des vitesses nulles, des normales pointant vers le haut et des indices filaires pour chaque face.
- `lignes 42-51`: Crée les buffers de positions, vitesses, normales, indices ainsi que le buffer uniforme de paramètres de simulation.
- `lignes 52-83`: Charge `physics.wgsl`, construit le layout partagé par les compute shaders et crée les pipelines physique/normales avec leurs bind groups.
- `lignes 85-113`: Alloue le bind group layout caméra, le render pipeline layout et le render pipeline final qui lit directement les storage buffers.
- `lignes 115-124`: Empile les scalaires de simulation, les informations de sphère et le spacing dans la payload uniforme puis l’envoie via la queue GPU.
- `lignes 126-142`: Enregistre les compute passes, répartit les workgroups sur la grille et soumet les commandes.
- `lignes 143-148`: Configure le render pass, bind les buffers et la caméra, puis dessine le tissu en line list via l’index buffer.

## Camera.py
- `lignes 1-19`: Stocke les paramètres de projection et initialise l’orbite (centre, rayon, azimut/élévation, état d’interaction et sensibilités).
- `lignes 21-26`: Convertit les paramètres sphériques en position cartésienne autour du centre suivi.
- `lignes 27-45`: Construit une matrice look-at à partir des axes dérivés de l’orbite.
- `lignes 47-56`: Calcule une projection perspective compatible WebGPU avec un clip range [0, 1].
- `lignes 58-78`: Traite les événements souris/molette pour mettre à jour azimut, élévation et rayon en contraignant l’élévation.

## Geometry.py
- `lignes 3-20`: Génère les attributs d’une sphère UV (position, normale, UV) via des meshgrids sphériques, puis les aplatit dans un buffer interleavé.
- `lignes 22-35`: Bâtit les indices triangulaires pour chaque bande longitudinale et retourne vertex/index arrays prêts à être uploadés.

## physics.wgsl
- `lignes 1-17`: Définit le bloc uniforme `SimParams`, incluant spacing pour aligner les longueurs de repos avec la géométrie CPU.
- `lignes 19-37`: Déclare la structure de sortie vertex et le bloc caméra utilisé par les stages render et compute.
- `lignes 40-56`: Fournit les helpers d’indexation et la force de ressort hookéenne.
- `lignes 59-146`: `cs_main` additionne gravité et damping (70-72), applique les ressorts structurels/cisaillement/flexion paramétrés par spacing (73-87), intègre vitesse/position (89-91), teste la collision sphère avec backtracking (93-118), corrige position et vitesse avec friction (120-142) puis écrit l’état mis à jour (144-145).
- `lignes 148-162`: `cs_normals` reconstruit les normales à partir des voisins immédiats pour l’éclairage.
- `lignes 164-188`: Les stages vertex/fragment consomment les sorties compute, projettent les sommets et appliquent un shading Blinn–Phong.

## sphere.wgsl
- `lignes 1-24`: Déclare les uniforms caméra/modèle ainsi que les structures d’E/S vertex partagées par le shader de la sphère.
- `lignes 26-36`: Le stage vertex transforme les attributs en espace monde, transmet position/normale et émet les coordonnées clip.
- `lignes 38-49`: Le stage fragment applique un éclairage diffus + ambiant avec une couleur tirée du uniform modèle.

## Notes théoriques WebGPU & Pipelines
- **Adapter GPU et négociation device (`main.py:18-34`)** : WebGPU sépare la sélection d’adapter (driver) de la création du logical device avec ses features (par ex. `vertex-writable-storage`). Ce modèle inspiré de Vulkan/Metal permet de valider les capacités avant d’allouer des ressources.
- **Classes de buffer et usage flags (`Cloth.py:42-51`, `main.py:30-34`)** : Le bitset `usage` décrit comment un buffer sera utilisé. Les storage buffers stockent l’état du tissu pour les compute shaders, tandis que le buffer uniforme de la caméra combine `UNIFORM | COPY_DST` pour accepter des mises à jour CPU chaque frame. Un mauvais usage flag déclenche des erreurs de validation ou des copies implicites coûteuses.
- **Bind group layouts vs bind groups (`Cloth.py:52-83`, `main.py:60-90`)** : Un layout est le contrat côté pipeline (bindings, visibilité, type de buffer). Les bind groups sont les instances runtime qui branchent les buffers réels. Les pipeline layouts listent ces layouts dans l’ordre et doivent correspondre aux annotations WGSL (`@group(0) @binding(2)`).
- **Compute pipelines et topologie de dispatch (`Cloth.py:75-148`, `physics.wgsl:59-146`)** : Les compute pipelines ne décrivent qu’un module et un entry point, tandis que la taille de workgroup est fixée en WGSL (`@workgroup_size(8, 8, 1)`). Le CPU doit donc lancer `ceil(width/8)` groupes pour couvrir la grille. Les barrières étant implicites entre passes compatibles, le tissu enchaîne physique puis normales sans synchronisation explicite.
- **Render pipelines et stages programmables (`Cloth.py:85-113`, `main.py:60-155`)** : Un render pipeline agrège shaders et état fixe (topology, culling, depth). Le tissu rend en line list via la duplication d’indices même si le WGSL produit des triangles, tandis que la sphère réemploie un pipeline séparé issu d’un WGSL inline. Le depth-stencil (`depth32float`, `less`) garantit l’ordre correct.
- **Encodage et soumission des commandes (`Cloth.py:126-148`, `main.py:136-155`)** : Les command buffers WebGPU sont immuables. On construit un command encoder, on démarre les compute/render passes, on lance les draw/dispatch, on clôt les passes puis on soumet. Ce modèle inspiré de Metal garantit une planification déterministe.
- **Packing et alignement des uniforms (`Cloth.py:115-124`, `physics.wgsl:1-17`)** : WGSL impose des alignements (par ex. 16 octets pour `mat4x4`). L’appel `struct.pack('12f2If', ...)` reproduit exactement la disposition de `SimParams`, y compris spacing et tailles de tissu. Un packing incorrect corrompt les lectures shader même si les bindings semblent valides.
- **Partage de ressources entre pipelines (`Cloth.py:52-113`, `main.py:60-155`)** : Le tissu conserve un unique bind group layout regroupant uniform + trois storage buffers. Ce même bind group sert aux stages compute et render, profitant de la capacité WebGPU à exposer un storage buffer comme source vertex lorsque `VERTEX` est inclus dans l’usage. Ainsi, aucun copier-coller intermédiaire n’est nécessaire pour afficher les données calculées.

## Repères pour les exigences
- **Édition du nombre de sommets du tissu (4 pts)** : Modifiez `width`, `height` et `spacing` directement dans `Cloth.__init__` (`Cloth.py:6-21`). Les positions sont régénérées côté CPU, ce qui permet d’ajuster facilement la résolution.
- **Transmission position/rayon de la sphère (2 pts)** : Le CPU packe `sph_pos` et `sph_r` dans le buffer de paramètres (`Cloth.py:115-124`) et le compute shader lit ces valeurs (`physics.wgsl:93-118`).
- **Paramètres de simulation éditables (2 pts)** : Le dictionnaire `self.params` dans `main.py:36-46` expose masses, constantes de raideur et damping. Ils sont envoyés aux shaders via `self.cloth.update_params` (`main.py:111-124`).
- **Gravité simulée par le compute shader (2 pts)** : La force de gravité est ajoutée dans `cs_main` (`physics.wgsl:70-72`), appliquant `-params.gravity * params.mass` à chaque sommet.
- **Le tissu ne traverse pas la sphère (2 pts)** : La détection continue et la projection sur `safe_radius` sont gérées dans `physics.wgsl:93-142`, garantissant que les sommets restent à la surface élargie.
- **Ressorts (loi de Hooke) simulés par le compute shader (4 pts)** : `spring_force` (`physics.wgsl:47-57`) calcule la force selon Hooke, et `cs_main` l’applique pour chaque voisin (`physics.wgsl:73-98`).
- **Trois types de ressorts (2 pts)** : Les sections structurelle, cisaillement et flexion sont chacune accumulées (`physics.wgsl:73-98`), couvrant les trois familles exigées.
- **Frottements tissu/sphère (2 pts)** : Après collision, les composantes normales et tangentielles de la vitesse sont ajustées avec un coefficient de friction (`physics.wgsl:120-142`), ce qui modélise les forces de glissement.
