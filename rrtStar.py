import math
import random
import time
import matplotlib.pyplot as plt
import matplotlib.patches as patches
import numpy as np

class Node:
    """
    RRT* Node: Now includes a 'cost' (distance from start).
    """
    def __init__(self, x, y):
        self.x = x
        self.y = y
        self.parent = None
        self.cost = 0.0  

class RRTStar:
    """
    RRT* Planner Implementation (Dynamic k-Nearest Variant).
    """
    def __init__(self, start, goal, obstacles, worldBounds, 
                 maxEdgeLen, goalSampleRate, maxIter):
        
        self.startNode = Node(start[0], start[1])
        self.goalNode = Node(goal[0], goal[1])
        
        self.obstacles = obstacles
        self.worldBounds = worldBounds
        
        self.maxEdgeLen = maxEdgeLen
        self.goalSampleRate = goalSampleRate
        self.maxIter = maxIter
        self.spaceDimension = 2 
        
        self.tree = [self.startNode]

    def planPath(self, checkpointsToVisualize=[]):
        """
        Runs the RRT* planning algorithm for a fixed number of iterations.
        Returns a dictionary of path lengths at specific iteration checkpoints.
        """
        
        pathLengthsAtCheckpoints = {}
        
        for i in range(1, self.maxIter + 1):
            
            qRandCoords = self.getRandomSample()

            
            qNear = self.getNearestNode(self.tree, qRandCoords)

            
            qNew = self.steer(qNear, qRandCoords)
            
            
            if self.isEdgeInCollision(qNear, qNew):
                if i in checkpointsToVisualize:
                    self.visualize(worldIter=i, path=self.getBestPath())
                continue

            
            k = self.calculateDynamicK(len(self.tree))
            qNeighbors = self.getNeighbors(qNew, k)

            
            qMin = qNear
            minCost = qNear.cost + self.distance(qNear, qNew)
            
            for qNeighbor in qNeighbors:
                newCost = qNeighbor.cost + self.distance(qNeighbor, qNew)
                if newCost < minCost and not self.isEdgeInCollision(qNeighbor, qNew):
                    minCost = newCost
                    qMin = qNeighbor
            
            qNew.parent = qMin
            qNew.cost = minCost
            
            self.tree.append(qNew)

            
            for qNeighbor in qNeighbors:
                newCost = qNew.cost + self.distance(qNew, qNeighbor)
                if newCost < qNeighbor.cost and not self.isEdgeInCollision(qNew, qNeighbor):
                    qNeighbor.parent = qNew
                    qNeighbor.cost = newCost
            
            
            if i in checkpointsToVisualize:
                self.visualize(worldIter=i, path=self.getBestPath())
            
            if i in [500, 1000, 2500]:
                if i not in pathLengthsAtCheckpoints:
                    pathLengthsAtCheckpoints[i] = self.getBestPathLength()

        
        if 500 not in pathLengthsAtCheckpoints: pathLengthsAtCheckpoints[500] = self.getBestPathLength()
        if 1000 not in pathLengthsAtCheckpoints: pathLengthsAtCheckpoints[1000] = self.getBestPathLength()
        if 2500 not in pathLengthsAtCheckpoints: pathLengthsAtCheckpoints[2500] = self.getBestPathLength()
            
        return pathLengthsAtCheckpoints


    def getBestPathLength(self):
        bestPathLen = float('inf')
        nodesNearGoal = [n for n in self.tree if self.distance(n, self.goalNode) <= self.maxEdgeLen]
        
        if not nodesNearGoal:
            return bestPathLen

        for node in nodesNearGoal:
            if not self.isEdgeInCollision(node, self.goalNode):
                pathLen = node.cost + self.distance(node, self.goalNode)
                bestPathLen = min(bestPathLen, pathLen)
                
        return bestPathLen

    def getBestPath(self):
        bestNode = None
        bestPathLen = float('inf')
        nodesNearGoal = [n for n in self.tree if self.distance(n, self.goalNode) <= self.maxEdgeLen]
        
        if not nodesNearGoal:
            return None

        for node in nodesNearGoal:
            if not self.isEdgeInCollision(node, self.goalNode):
                pathLen = node.cost + self.distance(node, self.goalNode)
                if pathLen < bestPathLen:
                    bestPathLen = pathLen
                    bestNode = node
        
        if bestNode:
            path = self.reconstructPath(bestNode)
            path.append((self.goalNode.x, self.goalNode.y))
            return path
        return None

    def calculateDynamicK(self, treeSize):
        """
        Calculates the k for k-nearest neighbors using the formula:
        k > e * (1 + 1/n) * log(|V|)
        """
        n = self.spaceDimension
        v = treeSize
        logV = math.log(max(2, v)) 
        k_float = math.e * (1 + 1/n) * logV
        return math.ceil(k_float)

    def getNeighbors(self, node, k):
        """
        Finds the k-nearest neighbors in the tree.
        """
        if not self.tree:
            return []
            
        distances = []
        for n in self.tree:
            dist = self.distance(n, node)
            distances.append((dist, n))
            
        distances.sort(key=lambda x: x[0])
        k = min(k, len(distances))
        neighbors = [n for dist, n in distances[:k]]
        return neighbors

    def getRandomSample(self):
        if random.random() < self.goalSampleRate:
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
        
        newNode = Node(toCoords[0], toCoords[1])
        if dist <= self.maxEdgeLen:
            if dist < 0.01: return Node(fromNode.x, fromNode.y)
            return newNode
        
        vecX = toCoords[0] - fromNode.x
        vecY = toCoords[1] - fromNode.y
        scale = self.maxEdgeLen / dist
        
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

    def visualize(self, worldIter, path=None):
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
        plt.title(f"RRT* Search Tree ({worldIter} iterations)")
        plt.grid(True)
        plt.show()

def getObstacles(worldId):
    """
    Returns obstacles for Figure 1.
    """
    if worldId == "Fig1_l25":
        
        return [[45, 25, 55, 75]]
    return []

def runExperiment(worldId, seed, checkpointsToVisualize=[]):
    """
    Runs one trial of RRT*.
    """
    random.seed(seed)
    
    start = (25, 50)
    goal = (75, 50)
    worldBounds = [0, 100, 0, 100]
    obstacles = getObstacles(worldId)
    
    params = {
        "maxEdgeLen": 2.5,
        "goalSampleRate": 0.01,
        "maxIter": 2500
    }
    
    planner = RRTStar(start, goal, obstacles, worldBounds, 
                      params["maxEdgeLen"], params["goalSampleRate"], 
                      params["maxIter"])
    
    pathLengths = planner.planPath(checkpointsToVisualize)
    
    return pathLengths

def runAllTrials(worldId, numTrials=100):
    """
    Runs numTrials for RRT* in a given world.
    """
    print(f"--- Running {numTrials} Trials for RRT* in World {worldId} ---")
    
    results = {
        500: [],
        1000: [],
        2500: []
    }
    
    for i in range(numTrials):
        if (i+1) % 10 == 0:
            print(f"Running trial {i+1}/{numTrials}...")
            
        seed = time.time() + i
        pathLengthsAtCheckpoints = runExperiment(worldId, seed)
        
        results[500].append(pathLengthsAtCheckpoints.get(500, float('inf')))
        results[1000].append(pathLengthsAtCheckpoints.get(1000, float('inf')))
        results[2500].append(pathLengthsAtCheckpoints.get(2500, float('inf')))
    
    print(f"--- Trials complete ---")
    return results

def plotHistograms(resultsData):
    """
    Plots three histograms for path length, one for each checkpoint,
    using a common x-axis and bins.
    """
    checkpoints = [500, 1000, 2500]
    
    
    all_paths = []
    for iterCount in checkpoints:
        valid_paths = [p for p in resultsData[iterCount] if p != float('inf')]
        all_paths.extend(valid_paths)

    if not all_paths:
        print("No successful paths found in any checkpoint. Skipping plots.")
        return

    min_len = np.min(all_paths)
    max_len = np.max(all_paths)
    
    bins = np.linspace(min_len, max_len, 30)

    
    fig, axes = plt.subplots(1, 3, figsize=(15, 5), sharey=True)
    fig.suptitle('Histogram of Path Lengths as Iterations Increase')
    
    colors = ['blue', 'orange', 'green']

    for i, iterCount in enumerate(checkpoints):
        ax = axes[i]
        
        
        valid_data = [p for p in resultsData[iterCount] if p != float('inf')]
        
        if valid_data:
            ax.hist(valid_data, bins=bins, alpha=0.7, 
                    label=f'{iterCount} Iterations', color=colors[i])
        
        ax.set_title(f"Path Lengths ({iterCount} Iterations)")
        ax.set_xlabel('Path Length')
        if i == 0:
            ax.set_ylabel('Number of Trials')
        ax.legend()
        ax.grid(True)
    
    plt.tight_layout() 
    plt.show()





if __name__ == "__main__":
    
    numTrials = 100
    worldId = "Fig1_l25"
    
    
    print("--- Generating Example Search Trees ---")
    print("Close each plot window to see the next one...")
    runExperiment(worldId, seed=time.time() + 1, checkpointsToVisualize=[500, 1000, 2500])
        
    
    resultsData = runAllTrials(worldId, numTrials)

    
    print("\n\n--- iii. Statistical Results Table ---")
    
    checkpoints = [500, 1000, 2500]
    
    print(f"| Statistic | 500 Iterations | 1000 Iterations | 2500 Iterations |")
    print("|:---|:---|:---|:---|")
    
    print(f"| Number of Trials | {numTrials} | {numTrials} | {numTrials} |")

    row = "| Percentage Solved"
    for iterCount in checkpoints:
        allPaths = resultsData[iterCount]
        solvedCount = sum(1 for p in allPaths if p != float('inf'))
        percent = (solvedCount / numTrials) * 100
        row += f" | {percent:.0f}%"
    print(row + " |")

    
    q1_500 = np.quantile(resultsData[500], 0.25)
    q2_500 = np.quantile(resultsData[500], 0.50)
    q3_500 = np.quantile(resultsData[500], 0.75)
    
    q1_1000 = np.quantile(resultsData[1000], 0.25)
    q2_1000 = np.quantile(resultsData[1000], 0.50)
    q3_1000 = np.quantile(resultsData[1000], 0.75)
    
    q1_2500 = np.quantile(resultsData[2500], 0.25)
    q2_2500 = np.quantile(resultsData[2500], 0.50)
    q3_2500 = np.quantile(resultsData[2500], 0.75)

    print(f"| 1st Quartile Path Len | {q1_500:.2f} | {q1_1000:.2f} | {q1_2500:.2f} |")
    print(f"| Median Path Len (2nd Q) | {q2_500:.2f} | {q2_1000:.2f} | {q2_2500:.2f} |")
    print(f"| 3rd Quartile Path Len | {q3_500:.2f} | {q3_1000:.2f} | {q3_2500:.2f} |")


    
    print("\n\n--- ii. Generating Histograms ---")
    plotHistograms(resultsData)

    print("\n--- RRT* Analysis Complete ---")