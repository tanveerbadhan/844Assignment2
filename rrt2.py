import math
import random
import time
import matplotlib.pyplot as plt
import matplotlib.patches as patches
import numpy as np

class Node:
    """
    RRT Node: Represents a state (x, y) in the configuration space.
    """
    def __init__(self, x, y):
        self.x = x
        self.y = y
        self.parent = None

class RRT:
    """
    RRT Planner Implementation (Unidirectional)
    """
    def __init__(self, start, goal, obstacles, worldBounds, 
                 edgeLength, goalBias, maxiIterations):
        
        self.startNode = Node(start[0], start[1])
        self.goalNode = Node(goal[0], goal[1])
        
        self.obstacles = obstacles 
        self.worldBounds = worldBounds
        
        self.edgeLength = edgeLength
        self.goalBias = goalBias
        self.maxiIterations = maxiIterations
        
        self.tree = [self.startNode]

    def planPath(self):
        """
        Runs the RRT planning algorithm.
        Returns: (path, iterations, numVertices)
        """
        for i in range(self.maxiIterations):
            
            qRandCoords = self.getRandomSample()

            
            qNear = self.getNearestNode(self.tree, qRandCoords)

            
            qNew = self.steer(qNear, qRandCoords)

            
            if not self.isEdgeInCollision(qNear, qNew):
                
                qNew.parent = qNear
                self.tree.append(qNew)

                
                if self.distance(qNew, self.goalNode) <= self.edgeLength:
                    if not self.isEdgeInCollision(qNew, self.goalNode):
                        self.goalNode.parent = qNew
                        return self.reconstructPath(self.goalNode), i + 1, len(self.tree)

        return None, self.maxiIterations, len(self.tree)

    def getRandomSample(self):
        if random.random() < self.goalBias:
            return (self.goalNode.x, self.goalNode.y)
        return (random.uniform(self.worldBounds[0], self.worldBounds[1]),
                random.uniform(self.worldBounds[2], self.worldBounds[3]))

    def getNearestNode(self, tree, coords):
        minDist = float('inf')
        nearestNode = None
        for node in tree:
            dist = self.distance(node, coords)
            if dist < minDist:
                minDist = dist
                nearestNode = node
        return nearestNode

    def steer(self, fromNode, toCoords):
        dist = self.distance(fromNode, toCoords)
        
        if dist <= self.edgeLength:
            if dist < 0.01: return Node(fromNode.x, fromNode.y)
            return Node(toCoords[0], toCoords[1])
        
        vecX = toCoords[0] - fromNode.x
        vecY = toCoords[1] - fromNode.y
        scale = self.edgeLength / dist
        
        newX = fromNode.x + vecX * scale
        newY = fromNode.y + vecY * scale
        
        return Node(newX, newY)

    def isCollision(self, node):
        for ob in self.obstacles:
            if ob[0] <= node.x <= ob[2] and ob[1] <= node.y <= ob[3]:
                return True
        return False

    def isEdgeInCollision(self, node1, node2):
        dist = self.distance(node1, node2)
        numSteps = int(math.ceil(dist / 0.5))
        
        if numSteps == 0:
            return False

        vecX = (node2.x - node1.x) / numSteps
        vecY = (node2.y - node1.y) / numSteps

        for i in range(numSteps + 1):
            x = node1.x + i * vecX
            y = node1.y + i * vecY
            if self.isCollision(Node(x, y)):
                return True
        return False

    def reconstructPath(self, node):
        path = []
        current = node
        while current is not None:
            path.append((current.x, current.y))
            current = current.parent
        return path[::-1] 

    def distance(self, node1, node2Coords):
        if isinstance(node1, Node): p1 = (node1.x, node1.y)
        else: p1 = node1
        if isinstance(node2Coords, Node): p2 = (node2Coords.x, node2Coords.y)
        else: p2 = node2Coords
        return math.sqrt((p1[0] - p2[0])**2 + (p1[1] - p2[1])**2)

    def calculatePathLength(self, path):
        length = 0.0
        for i in range(len(path) - 1):
            length += self.distance(path[i], path[i+1])
        return length

    def visualize(self, path=None, worldId=None):
        fig, ax = plt.subplots()
        ax.set_xlim(self.worldBounds[0], self.worldBounds[1])
        ax.set_ylim(self.worldBounds[2], self.worldBounds[3])
        ax.set_aspect('equal')

        for ob in self.obstacles:
            width = ob[2] - ob[0]
            height = ob[3] - ob[1]
            rect = patches.Rectangle((ob[0], ob[1]), width, height, 
                                     linewidth=1, edgecolor='black', facecolor='gray')
            ax.add_patch(rect)

        ax.plot(self.startNode.x, self.startNode.y, 'go', markersize=10, label='Start')
        ax.plot(self.goalNode.x, self.goalNode.y, 'ro', markersize=10, label='Goal')

        for node in self.tree:
            if node.parent:
                ax.plot([node.x, node.parent.x],
                        [node.y, node.parent.y],
                        '-', color='c', linewidth=0.5)

        if path:
            pathX, pathY = zip(*path)
            ax.plot(pathX, pathY, 'b-', linewidth=2, label='Final Path')

        ax.legend(loc='upper left')
        
        if worldId is not None:
            plt.title(f"RRT Planning (World {worldId})")
        else:
            plt.title("RRT Planning")
        plt.grid(True)
        plt.show()





def createTrap(trapCenter, gapSide="LEFT"):
    """
    Creates the 5 rectangles for a C-shaped bug trap.
    """
    cx, cy = trapCenter
    g = 2      
    gy = cy    
    
    w_out = 30
    h_out = 30
    w_in = 20
    h_in = 20
    
    
    x_out_min = cx - w_out/2
    x_out_max = cx + w_out/2
    y_out_min = cy - h_out/2
    y_out_max = cy + h_out/2
    
    
    x_in_min = cx - w_in/2
    x_in_max = cx + w_in/2
    y_in_min = cy - h_in/2
    y_in_max = cy + h_in/2
    
    
    gap_y_min = gy - g/2
    gap_y_max = gy + g/2
    
    walls = [
        
        [x_out_min, y_in_max, x_out_max, y_out_max],
        
        [x_out_min, y_out_min, x_out_max, y_in_min],
    ]
    
    if gapSide == "LEFT":
        
        walls.append([x_in_max, y_in_min, x_out_max, y_in_max])
        
        walls.append([x_out_min, gap_y_max, x_in_min, y_out_max])
        
        walls.append([x_out_min, y_out_min, x_in_min, gap_y_min])
    
    elif gapSide == "RIGHT":
        
        walls.append([x_out_min, y_out_min, x_in_min, y_in_max])
        
        walls.append([x_in_max, gap_y_max, x_out_max, y_out_max])
        
        walls.append([x_in_max, y_out_min, x_out_max, gap_y_min])
        
    return walls

def getObstacles(worldId):
    """
    Returns a list of obstacle coordinates [x_min, y_min, x_max, y_max]
    for the specified world.
    """
    startPos = (25, 50)
    goalPos = (75, 50)
    
    if worldId == "2a":
        
        return createTrap(trapCenter=startPos, gapSide="LEFT")
        
    elif worldId == "2b":
        
        return createTrap(trapCenter=goalPos, gapSide="RIGHT")
        
    elif worldId == "2c":
        
        trap1 = createTrap(trapCenter=startPos, gapSide="LEFT")
        trap2 = createTrap(trapCenter=goalPos, gapSide="RIGHT")
        return trap1 + trap2
        
    return []

def runExperiment(worldId, seed, doVisualize=False):
    """
    Runs one trial of RRT.
    """
    random.seed(seed)
    
    start = (25, 50)
    goal = (75, 50)
    worldBounds = [0, 100, 0, 100]
    obstacles = getObstacles(worldId)
    
    params = {
        "edgeLength": 2.5,
        "goalBias": 0.01, 
        "maxiIterations": 20000 
    }
    
    planner = RRT(start, goal, obstacles, worldBounds, 
                  params["edgeLength"], params["goalBias"], params["maxiIterations"])
    
    path, iterations, numVertices = planner.planPath()
    
    if doVisualize:
        planner.visualize(path, worldId=worldId)
    
    if path:
        length = planner.calculatePathLength(path)
        return True, iterations, numVertices, length
    else:
        return False, iterations, numVertices, None

def runAllTrials(worldId, numTrials=100):
    """
    Runs numTrials for RRT in a given world.
    """
    print(f"--- Running {numTrials} Trials for RRT in World {worldId} ---")
    results = {
        'iterations': [],
        'vertices': [],
        'lengths': []
    }
    successCount = 0
    
    for i in range(numTrials):
        seed = time.time() + i
        success, iterations, vertices, length = runExperiment(worldId, seed)
        
        if success:
            successCount += 1
            results['iterations'].append(iterations)
            results['vertices'].append(vertices)
            results['lengths'].append(length)
    
    print(f"Success rate: {successCount}/{numTrials}")
    return results, successCount

def plotAllHistograms(resultsData, worldIds):
    """
    Plots histograms for all worlds side-by-side with a common x-axis.
    """
    
    all_iterations = []
    for w in worldIds:
        if resultsData[f'RRT-{w}'][0]['iterations']:
            all_iterations.extend(resultsData[f'RRT-{w}'][0]['iterations'])
    
    if not all_iterations:
        print("No successful trials for any world. Skipping plots.")
        return

    min_iter = np.min(all_iterations)
    max_iter = np.max(all_iterations)
    bins_iter = np.linspace(min_iter, max_iter, 30) 

    
    fig, axes = plt.subplots(1, len(worldIds), 
                             figsize=(5 * len(worldIds), 5), 
                             sharey=True)
    fig.suptitle('Histogram of Iterations to Find Path')
    
    
    if len(worldIds) == 1:
        axes = [axes]

    for i, worldId in enumerate(worldIds):
        ax = axes[i]
        
        
        
        results = resultsData[f'RRT-{worldId}'][0]['iterations']
        
        if results:
            ax.hist(results, bins=bins_iter, alpha=0.7, label=f'World {worldId}')
        
        ax.set_title(f"RRT (World {worldId})")
        ax.set_xlabel('Iterations')
        if i == 0:
            ax.set_ylabel('Number of Paths')
        ax.legend()
        ax.grid(True)
    
    plt.tight_layout() 
    plt.show()

    
    all_vertices = []
    for w in worldIds:
        if resultsData[f'RRT-{w}'][0]['vertices']:
            all_vertices.extend(resultsData[f'RRT-{w}'][0]['vertices'])
    
    min_vert = np.min(all_vertices)
    max_vert = np.max(all_vertices)
    bins_vert = np.linspace(min_vert, max_vert, 30) 

    fig, axes = plt.subplots(1, len(worldIds), 
                             figsize=(5 * len(worldIds), 5), 
                             sharey=True)
    fig.suptitle('Histogram of Vertices in Tree')

    if len(worldIds) == 1:
        axes = [axes]
        
    for i, worldId in enumerate(worldIds):
        ax = axes[i]

        
        
        results = resultsData[f'RRT-{worldId}'][0]['vertices']
        
        if results:
            ax.hist(results, bins=bins_vert, alpha=0.7, label=f'World {worldId}')
            
        ax.set_title(f"RRT (World {worldId})")
        ax.set_xlabel('Number of Vertices')
        if i == 0:
            ax.set_ylabel('Number of Paths')
        ax.legend()
        ax.grid(True)
    
    plt.tight_layout()
    plt.show()

if __name__ == "__main__":
    
    numTrials = 100
    worldIds = ["2a", "2b", "2c"]
    
    resultsData = {}

    
    print("--- Generating Example Search Trees for RRT ---")
    for worldId in worldIds:
        runExperiment(worldId, seed=time.time() + 1, doVisualize=True)
        
    
    for worldId in worldIds:
        key = f"RRT-{worldId}"
        results, successCount = runAllTrials(worldId, numTrials)
        resultsData[key] = (results, successCount)

    
    print("\n\n--- RRT Statistical Results Table ---")
    
    def getMedian(data, key):
        if not data[key]: return "N/A"
        val = np.median(data[key])
        if key == 'lengths': return f"{val:.2f}"
        return f"{val:.0f}"

    print("| Statistic | RRT (2a) | RRT (2b) | RRT (2c) |")
    print("|:---|:---|:---|:---|")
    
    row = "| Trials (Successful)"
    for w in worldIds: row += f" | {resultsData[f'RRT-{w}'][1]}"
    print(row + " |")

    row = "| Median Iterations"
    for w in worldIds: row += f" | {getMedian(resultsData[f'RRT-{w}'][0], 'iterations')}"
    print(row + " |")
    
    row = "| Median Vertices"
    for w in worldIds: row += f" | {getMedian(resultsData[f'RRT-{w}'][0], 'vertices')}"
    print(row + " |")
    
    row = "| Median Path Length"
    for w in worldIds: row += f" | {getMedian(resultsData[f'RRT-{w}'][0], 'lengths')}"
    print(row + " |")

    
    print("\n\n--- Generating RRT Histograms ---")
    
    plotAllHistograms(resultsData, worldIds)

    print("\n--- RRT Analysis Complete ---")